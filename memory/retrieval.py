"""Pick which memories go into a new conversation. No LLM, no network: ~1 ms.

- always_on memories (how to answer: style, units, language, diet) are always included.
- Everything else is included only if the user's message is about that topic
  (keyword overlap). This is the "not creepy" rule: no bringing things up out of nowhere.
- Sensitive memories need a match too, and are never always_on.
- Expired memories are skipped (and can be purged by a nightly job).
"""
from __future__ import annotations

from datetime import date

from .schema import Memory
from .text import tokens

MAX_CONTEXTUAL = 5


def is_expired(m: Memory, today: date) -> bool:
    return bool(m.expires_at) and date.fromisoformat(m.expires_at[:10]) <= today


def score(m: Memory, msg_tokens: set[str]) -> int:
    have = tokens(" ".join(m.keywords)) | tokens(m.text)
    return len(have & msg_tokens)


def select(memories: list[Memory], message: str, today: date) -> tuple[list[Memory], list[Memory]]:
    """Return (always_on, relevant)."""
    live = [m for m in memories if not is_expired(m, today)]
    core = [m for m in live if m.always_on and not m.sensitive]
    msg_t = tokens(message)
    scored = [(score(m, msg_t), m) for m in live if m not in core]
    relevant = [m for s, m in sorted(scored, key=lambda x: -x[0]) if s > 0][:MAX_CONTEXTUAL]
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
