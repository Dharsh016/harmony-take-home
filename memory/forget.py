"""Detect "forget ..." requests and find which memories they point at."""
from __future__ import annotations

import re

from .schema import Memory
from .text import tokens

THAT = "__that__"  # "forget that" with no object: the memory last touched in this chat

_PATTERNS = [
    # "forget what I told you about my job search"
    r"\bforget (?:what i (?:told|said to) you about|everything about|about|the fact that|that)\s+(?P<x>.+)",
    # "don't remember / don't store / delete / remove X"
    r"\b(?:don'?t|do not|stop) (?:remember(?:ing)?|stor(?:e|ing)|sav(?:e|ing)|keep(?:ing)?)\s+(?:that\s+)?(?P<x>.+)",
    r"\b(?:delete|remove|erase) (?:the )?(?:memory|memories)? ?(?:about|of|that)\s+(?P<x>.+)",
    r"\bolvida (?:lo de|que)\s+(?P<x>.+)",  # basic Spanish
    # "forget my diabetes" -- only as a command (sentence start or after please/can you),
    # so "I always forget my keys" is not a forget request.
    r"(?:^|[.!?]\s*|please |can you |could you )forget (?P<x>.+)",
]
_BARE = re.compile(r"\b(forget (that|it|this)|olvida eso)\s*[.!]*\s*$", re.I)


def parse_forget(message: str) -> str | None:
    """Return the thing to forget, THAT for a bare "forget that", or None."""
    msg = message.strip()
    if _BARE.search(msg):
        return THAT
    for p in _PATTERNS:
        m = re.search(p, msg, re.I)
        if m:
            target = re.split(r"[,.;!?]| because | since ", m.group("x"), maxsplit=1)[0].strip()
            # "don't store that" / "I don't want that stored" refer back
            if target.lower() in {"that", "it", "this", "that stored", "it stored"}:
                return THAT
            return target or THAT
    if re.search(r"\bi don'?t want (that|this|it) (stored|saved|remembered)\b", msg, re.I):
        return THAT
    return None


def match(memories: list[Memory], target: str) -> list[Memory]:
    """Memories that share the most meaningful words with the target."""
    want = tokens(target)
    if not want:
        return []
    scored = []
    for m in memories:
        have = tokens(m.text) | tokens(" ".join(m.keywords)) | tokens(m.key.replace("_", " "))
        s = len(want & have)
        if s:
            scored.append((s, m))
    if not scored:
        return []
    best = max(s for s, _ in scored)
    return [m for s, m in scored if s == best]
