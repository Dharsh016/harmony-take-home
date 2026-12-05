"""Data types shared across the memory layer."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Category = Literal["preference", "profile", "person", "project", "event", "health", "other"]
OpType = Literal["add", "update", "delete"]


@dataclass
class Message:
    role: str
    content: str


@dataclass
class Conversation:
    conversation_id: str
    user_id: str
    started_at: str
    messages: list[Message]

    @classmethod
    def from_dict(cls, d: dict) -> "Conversation":
        return cls(
            conversation_id=d["conversation_id"],
            user_id=d["user_id"],
            started_at=d["started_at"],
            messages=[Message(m["role"], m["content"]) for m in d["messages"]],
        )


@dataclass
class Memory:
    user_id: str
    key: str  # stable slot, e.g. "home_city"; same key = same fact
    text: str  # human readable, e.g. "Lives in Pune (Baner area)"
    category: str = "other"
    sensitive: bool = False
    always_on: bool = False  # include in every new conversation (style, units, diet)
    keywords: list[str] = field(default_factory=list)  # topics that make it relevant
    expires_at: str | None = None  # ISO date; ignored after this
    source: str | None = None  # conversation id that produced it
    id: int | None = None
    created_at: str | None = None
    updated_at: str | None = None
    last_used_at: str | None = None  # last time it was put into a chat (for fading)
    use_count: int = 0


@dataclass
class MemoryOp:
    """One change proposed by an extractor. Policy decides if it is applied."""

    op: OpType
    key: str
    text: str = ""
    category: str = "other"
    sensitive: bool = False
    always_on: bool = False
    keywords: list[str] = field(default_factory=list)
    expires_at: str | None = None
    # Why the extractor thinks this is allowed / what triggered it
    explicit_consent: bool = False  # user asked us to remember it
    about_child: bool = False
    about_user: bool = True  # False for fiction, third parties, etc.
    reason: str = ""


@dataclass
class ExtractionResult:
    ops: list[MemoryOp]
    opt_out: bool = False  # user asked not to save anything from this chat
    speaker_is_owner: bool = True  # False if someone else is using the account
