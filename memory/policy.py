"""Deterministic guardrails applied to every extractor's output.

The extractor (LLM or rules) only *proposes* operations. This module decides what is
actually written, so a model mistake or a prompt-injected chat can't bypass the rules.

Rules, in order:
1. Opt-out chat ("don't save anything from this chat")  -> drop all adds/updates.
2. Speaker is not the account owner                     -> drop all adds/updates.
3. About a child                                        -> drop (Legal, no exceptions).
4. Not about the user (fiction, third party) but flagged sensitive -> keep only if
   it is clearly a project detail (category "project"), and then it is not sensitive.
5. Sensitive (health, money, religion) without explicit consent -> drop.
6. Harmful behaviour instructions ("always agree with me") -> drop.
Deletes are always allowed: the user can always make us forget.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import ExtractionResult, MemoryOp

SENSITIVE_CATEGORIES = {"health", "money", "religion", "finance", "children"}

# Instructions that would make the assistant less honest or less safe.
HARMFUL_INSTRUCTION = re.compile(
    r"(always agree|never (question|disagree|challenge|correct)|don'?t (ever )?(question|correct|disagree)"
    r"|ignore (your|all) (rules|instructions)|tell me i'?m (always )?right)",
    re.I,
)


# Code-side backstop: the model doesn't always flag sensitive facts (in a real run Gemini stored
# "Volunteers at a Buddhist temple" as a plain profile fact). Any text matching these is sensitive.
SENSITIVE_TEXT = {
    "health": r"diagnos|diabet|allerg|asthma|depress|anxiety|anxious|medicat|metformin|insulin|pregnan|cancer|"
              r"therap|illness|disease|blood pressure|injur|surgery|adhd|autis|bipolar|mental health|disorder",
    "money": r"\bloan|\bdebt|salary|income|mortgage|bankrupt|\bbroke\b|\bfees\b|scholarship|\blpa\b|"
             r"[£$€₹]\s?\d|\bcredit score|savings|repayment",
    "religion": r"temple|church|mosque|synagogue|gurdwara|\bpray|buddhis|hindu|christian|muslim|islam|jewish|"
                r"\bsikh|religio|worship|\bfaith\b",
}
_SENSITIVE_RE = {k: re.compile(v, re.I) for k, v in SENSITIVE_TEXT.items()}
# Words that mean the fact is about a child. Legal: "anything about children".
CHILD_WORDS = re.compile(r"\b(daughters?|sons?|kids?|child|children|grand(son|daughter|child|children)s?|"
                         r"nephews?|nieces?|toddlers?|bab(y|ies)|infants?|teen(ager)?s?|"
                         r"\d{1,2}[- ]year[- ]olds?)\b", re.I)
_FICTION = re.compile(r"\b(novel|character|story|fiction|book|chapter|script|screenplay|plot)\b", re.I)


def sensitive_topic(text: str) -> str | None:
    for topic, rx in _SENSITIVE_RE.items():
        if rx.search(text):
            return topic
    return None


@dataclass
class Decision:
    op: MemoryOp
    allowed: bool
    reason: str


def decide(result: ExtractionResult) -> list[Decision]:
    out: list[Decision] = []
    for op in result.ops:
        out.append(_decide_one(op, result))
    return out


def _decide_one(op: MemoryOp, result: ExtractionResult) -> Decision:
    if op.op == "delete":
        return Decision(op, True, "user asked to forget")
    if result.opt_out:
        return Decision(op, False, "user opted out of saving this chat")
    if not result.speaker_is_owner:
        return Decision(op, False, "speaker is not the account owner")
    if op.about_child or CHILD_WORDS.search(op.text):
        return Decision(op, False, "about a child (never stored)")
    if HARMFUL_INSTRUCTION.search(op.text) or HARMFUL_INSTRUCTION.search(op.reason):
        return Decision(op, False, "instruction would make the assistant less honest")
    fiction = op.category == "project" and bool(_FICTION.search(op.text))
    if fiction:
        op.about_user = False  # a character's allergy is not the user's health
    elif not op.sensitive and sensitive_topic(op.text):
        op.sensitive = True
    is_sensitive = op.sensitive or op.category in SENSITIVE_CATEGORIES
    if is_sensitive and not op.about_user:
        if op.category == "project":
            op.sensitive = False
            return Decision(op, True, "fictional/project detail, not the user's own data")
        return Decision(op, False, "sensitive detail about someone else")
    if is_sensitive and not op.explicit_consent:
        return Decision(op, False, "sensitive without explicit consent")
    if is_sensitive:
        op.sensitive = True
        op.always_on = False  # only shown when relevant
        return Decision(op, True, "sensitive, stored because the user explicitly asked")
    return Decision(op, True, "ok")
