"""Pick which memories go into a new conversation. No LLM, no network: well under 1 ms.

- always_on memories (how to answer: style, units, language, diet) are always included.
- Everything else is included only if the user's message is about that topic:
  shared words (strong signal) + shared concepts (meaning, see concepts.py).
  This is the "not creepy" rule: no bringing things up out of nowhere.
- Sensitive memories need a direct word match and are never always_on. One exception:
  facts that affect eating (diet, food allergy, diabetes...) are also included for any food
  message (safety).
- Optional local embeddings (embeddings.py) also spot food messages that use none of the
  listed words, and add very close message-to-memory matches.
- Memories fade: the score is weighted by recency (half-life 90 days since last used
  or updated), so stale facts lose to fresh ones. `MemoryService.prune()` deletes
  memories unused for a long time.
- Expired memories are skipped.
"""
from __future__ import annotations

import re
from datetime import date, datetime

from .concepts import concepts
from .embeddings import SENSITIVE_SIM_THRESHOLD, SIM_THRESHOLD, cosine
from .schema import Memory
from .text import stem, tokens

# Which facts matter for food advice. Written as rules because the small embedding model could
# not tell a shellfish allergy from a pollen allergy (see embeddings.py).
FOOD_HEALTH = re.compile(r"diabet|coeliac|celiac|gluten|lactose|intoleran|cholesterol|blood pressure", re.I)
NON_FOOD_ALLERGY = re.compile(r"pollen|hay ?fever|dust|mite|penicillin|antibiotic|latex|\bcats?\b|\bdogs?\b|"
                              r"pet dander|\bbees?\b|sting|mould|mold|nickel", re.I)
MAX_CONTEXTUAL = 5
WORD_WEIGHT = 1.0
CONCEPT_WEIGHT = 0.6
MIN_SCORE = 0.6  # at least one shared concept or one shared word
HALF_LIFE_DAYS = 90
# Everyday verbs/words that say nothing about topic ("write a widget test" is not about a novel)
GENERIC = {stem(w) for w in """write writing make help plan give use using need know good new best time
day week today tonight idea ideas thing things way start get try want tell show work""".split()}


def is_expired(m: Memory, today: date) -> bool:
    return bool(m.expires_at) and date.fromisoformat(m.expires_at[:10]) <= today


def last_active(m: Memory) -> date | None:
    stamp = m.last_used_at or m.updated_at
    return datetime.fromisoformat(stamp).date() if stamp else None


def freshness(m: Memory, today: date) -> float:
    d = last_active(m)
    if not d:
        return 1.0
    return 0.5 ** (max((today - d).days, 0) / HALF_LIFE_DAYS)


def affects_food(m: Memory) -> bool:
    if m.key == "diet":
        return True
    if m.key == "allergies":  # one slot may hold several: "pollen allergy; shellfish allergy"
        return any(not NON_FOOD_ALLERGY.search(part) for part in m.text.split(";"))
    return bool(FOOD_HEALTH.search(m.text))


def score(m: Memory, msg_tokens: set[str], msg_concepts: set[str], similarity: float = 0.0) -> float:
    have = tokens(" ".join(m.keywords)) | tokens(m.text) | tokens(m.key.replace("_", " "))
    word = len((have & msg_tokens) - GENERIC)
    if "food" in msg_concepts and affects_food(m):
        word = max(word, 1)  # counts as a direct hit, whatever food words were used
    close = similarity >= (SENSITIVE_SIM_THRESHOLD if m.sensitive else SIM_THRESHOLD)
    if m.sensitive and word == 0 and not close:
        return 0.0  # sensitive facts need a direct topic hit, never a loose concept match
    concept = len(concepts(have - GENERIC) & msg_concepts)
    return WORD_WEIGHT * word + CONCEPT_WEIGHT * concept + (similarity if close else 0.0)


def select(memories: list[Memory], message: str, today: date, embedder=None,
           vectors: dict[str, list[float]] | None = None) -> tuple[list[Memory], list[Memory]]:
    """Return (always_on, relevant)."""
    live = [m for m in memories if not is_expired(m, today)]
    core = [m for m in live if m.always_on and not m.sensitive]
    msg_t = tokens(message)
    msg_c = concepts(msg_t - GENERIC)
    msg_v = embedder.embed([message])[0] if embedder and message.strip() and live else None
    if msg_v and embedder.is_food(msg_v):
        msg_c = msg_c | {"food"}
    scored = []
    for m in live:
        if m in core:
            continue
        v = (vectors or {}).get(m.key)
        s = score(m, msg_t, msg_c, cosine(msg_v, v) if msg_v and v else 0.0)
        if s >= MIN_SCORE:
            scored.append((s * (0.5 + 0.5 * freshness(m, today)), m))
    relevant = [m for _, m in sorted(scored, key=lambda x: -x[0])][:MAX_CONTEXTUAL]
    return core, relevant


def render(core: list[Memory], relevant: list[Memory]) -> str:
    """The block that goes into the assistant's system prompt."""
    if not core and not relevant:
        return ""
    lines = ["What you remember about this user (use it quietly; don't recite it or say "
             "'I remember'; if it conflicts with what they say now, trust what they say now):"]
    for m in core:
        lines.append(f"- {m.text}")
    for m in relevant:
        tag = " [sensitive: the user chose to share this; use only for this topic]" if m.sensitive else ""
        lines.append(f"- {m.text}{tag}")
    return "\n".join(lines)
