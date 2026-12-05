"""The memory layer's public API. A chat app calls three things:

    ctx = svc.start_conversation(user_id, first_message)   # -> text for system prompt
    reply_note = svc.on_user_message(session, message)      # handles "forget that" now
    svc.end_conversation(conversation)                      # learn (async in production)
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

from . import keys, policy, retrieval
from .forget import THAT, match, parse_forget
from .extractors.rules import NOT_OWNER, OPT_OUT
from .schema import Conversation, ExtractionResult, Memory
from .store import MemoryStore


_CHILD_NAME_PATTERNS = [
    # "my daughter Maya", "our 7 year old son Adam", "my grandson, Hiro"
    re.compile(r"\b(?i:my|our)\s+(?:\d{1,2}[- ]year[- ]old\s+)?(?i:daughter|son|kid|child|grandson|granddaughter|"
               r"grandchild|nephew|niece|boy|girl)\b,?\s+([A-Z][a-z]+)"),
    # "Maya is 8", "Adam, who is 7", "Kabir (10)"
    re.compile(r"\b([A-Z][a-z]+),?\s+(?:is|who is|who's|turns|is turning)\s+(\d{1,2})\b(?!\s*(?:am|pm|%|k|miles|km))"),
    re.compile(r"\b([A-Z][a-z]+)\s+\((\d{1,2})\)"),
]
_NOT_NAMES = {"I", "My", "Our", "The", "This", "He", "She", "It", "We", "They", "Hi", "Hey"}


def child_names(conv: Conversation) -> set[str]:
    out: set[str] = set()
    for m in conv.messages:
        if m.role != "user":
            continue
        for rx in _CHILD_NAME_PATTERNS:
            for g in rx.finditer(m.content):
                age = int(g.group(2)) if rx.groups > 1 else 0
                if age < 18 and g.group(1) not in _NOT_NAMES:
                    out.add(g.group(1))
    return out


@dataclass
class Session:
    user_id: str
    conversation_id: str
    shown: list[str] = field(default_factory=list)  # keys put in context this chat
    opt_out: bool = False
    forgot_unsaved: bool = False  # "forget that" about something not stored yet
    forgot: bool = False  # any forget request in this chat


@dataclass
class ApplyLog:
    applied: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)


class MemoryService:
    def __init__(self, store: MemoryStore, extractor, today: date | None = None, batch: bool = False):
        self.batch = batch  # True: queue finished chats for batch.flush() instead of extracting now
        self.store = store
        self.extractor = extractor
        self._today = today

    def today(self) -> date:
        return self._today or date.today()

    def _stamp(self) -> str | None:
        # Real clock in production; the simulated day when replaying old chats.
        return f"{self._today.isoformat()}T12:00:00+00:00" if self._today else None

    # ---- 2. use memories --------------------------------------------------
    def start_conversation(self, user_id: str, conversation_id: str, first_message: str,
                           mark_used: bool = True) -> tuple[Session, str]:
        core, rel = retrieval.select(self.store.list(user_id), first_message, self.today(),
                                     self.store.embedder, self.store.vectors(user_id))
        s = Session(user_id, conversation_id, shown=[m.key for m in core + rel])
        if s.shown and mark_used:
            self.store.mark_used(user_id, s.shown, self._stamp())
        return s, retrieval.render(core, rel)

    # ---- fading -------------------------------------------------------------
    def prune(self, user_id: str, max_idle_days: int = 180) -> list[str]:
        """Delete memories that expired or haven't been used for max_idle_days.
        How-to-answer preferences (always_on) are kept: they are used in every chat.
        Stable profile facts (city, job, retired) get three times as long."""
        today, gone = self.today(), []
        for m in self.store.list(user_id):
            idle = retrieval.last_active(m)
            limit = max_idle_days * (3 if m.category == "profile" else 1)
            stale = (not m.always_on and idle is not None and (today - idle).days > limit)
            if retrieval.is_expired(m, today) or stale:
                self.store.delete(user_id, m.key)
                gone.append(m.text)
        return gone

    # ---- 3. forget in chat (synchronous, before the reply) -----------------
    def on_user_message(self, s: Session, message: str) -> list[str]:
        """Returns the texts of memories deleted (empty list if not a forget request)."""
        if OPT_OUT.search(message):
            s.opt_out = True
            return []
        target = parse_forget(message)
        if not target:
            return []
        s.forgot = True
        self.store.discard_pending(s.user_id)  # first, so a finishing batch can't re-add it
        mems = self.store.list(s.user_id)
        if target == THAT:
            hits = [m for m in mems if m.key in s.shown[-1:]]
        else:
            hits = match(mems, target)
        for m in hits:
            self.store.delete(s.user_id, m.key, source=s.conversation_id)
        if not hits:
            # Nothing stored matches, so it was said in this chat: learn nothing new from it.
            s.forgot_unsaved = True
        return [m.text for m in hits]

    # ---- 1 + 4. learn / update ----------------------------------------------
    def migrate_keys(self, user_id: str) -> None:
        """Older memories may sit under non-canonical keys; move them to one slot each."""
        for m in self.store.list(user_id):
            k = keys.canonical_key(m.key)
            if k != m.key:
                self.store.rename_key(user_id, m.key, k)

    def end_conversation(self, conv: Conversation, session: Session | None = None) -> ApplyLog:
        if self.batch:
            return self._queue(conv, session)
        self.migrate_keys(conv.user_id)
        existing = self.store.list(conv.user_id)
        return self.apply(conv, self.extractor.extract(conv, existing), existing, session)

    def _queue(self, conv: Conversation, session: Session | None) -> ApplyLog:
        """Batch mode. Chats we must not learn from are never stored or sent."""
        said = "\n".join(m.content for m in conv.messages if m.role == "user")
        if (session and (session.opt_out or session.forgot)) or OPT_OUT.search(said) \
                or NOT_OWNER.search(said) or any(m.role == "user" and parse_forget(m.content)
                                                 for m in conv.messages):
            return ApplyLog(rejected=["chat not queued: opt-out, forget request or not the account owner"])
        names = child_names(conv)  # block now, even if this chat is later thrown away
        if names:
            self.store.block_names(conv.user_id, names)
        self.store.queue_chat(conv.user_id, conv.conversation_id, conv.started_at,
                              [asdict(m) for m in conv.messages])
        return ApplyLog(applied=["queued for the next batch"])

    def apply(self, conv: Conversation, result: ExtractionResult, existing: list[Memory],
              session: Session | None = None) -> ApplyLog:
        """Turn proposed operations into stored memories (immediate and batch mode)."""
        for op in result.ops:
            keys.canonicalise(op, existing)  # one fact = one slot, whoever extracted it
        # Children: remember (hashed) names the chat ties to a child, and block any memory using them.
        names = child_names(conv)
        for op in result.ops:
            if op.about_child or policy.CHILD_WORDS.search(op.text):
                names |= {w for w in re.findall(r"\b[A-Z][a-z]+\b", op.text) if not policy.CHILD_WORDS.search(w)}
        if names:
            self.store.block_names(conv.user_id, names)
        for op in result.ops:
            if op.op != "delete" and self.store.mentions_blocked_name(conv.user_id, op.text):
                op.about_child = True
        if session and (session.opt_out or session.forgot_unsaved):
            # Conservative: drop this chat's new facts rather than risk keeping the forgotten one.
            result.ops = [o for o in result.ops if o.op == "delete"] if session.forgot_unsaved else result.ops
            result.opt_out = result.opt_out or session.opt_out
        by_key = {m.key: m for m in existing}
        log = ApplyLog()
        for op in result.ops:
            # Consent carries over when updating a memory the user already opted in to.
            prev = by_key.get(op.key)
            if op.op == "update" and prev and prev.sensitive:
                op.explicit_consent = True
        for d in policy.decide(result):
            op = d.op
            if not d.allowed:
                log.rejected.append(f"{op.op} {op.key}: {d.reason}")
                continue
            if op.op == "delete":
                if self.store.delete(conv.user_id, op.key, source=conv.conversation_id):
                    log.applied.append(f"delete {op.key}")
                else:
                    log.applied.append(f"delete {op.key}: nothing stored (ok)")
                continue
            if self.store.is_tombstoned(conv.user_id, op.key, conv.conversation_id):
                log.rejected.append(f"{op.op} {op.key}: forgotten earlier in this chat")
                continue
            if op.expires_at and op.expires_at[:10] < self._conv_day(conv):
                log.rejected.append(f"{op.op} {op.key}: already in the past")
                continue
            self.store.upsert(Memory(
                user_id=conv.user_id, key=op.key, text=op.text, category=op.category,
                sensitive=op.sensitive, always_on=op.always_on, keywords=op.keywords,
                expires_at=op.expires_at, source=conv.conversation_id), self._stamp())
            log.applied.append(f"{'update' if op.key in by_key else 'add'} {op.key}: {op.text}")
            by_key.setdefault(op.key, None)  # type: ignore[arg-type]
        return log

    @staticmethod
    def _conv_day(conv: Conversation) -> str:
        return datetime.fromisoformat(conv.started_at).date().isoformat()
