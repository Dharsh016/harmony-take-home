"""SQLite-backed memory store.

One server-side store keyed by user_id, so phone and laptop see the same memories.
Deletes are hard deletes. The one place a raw chat is kept is `pending_chats` (batch mode
only), until its result is applied; any forget or delete by the user empties it for that user.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from array import array
from contextlib import contextmanager
from datetime import datetime, timezone

from .schema import Memory

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,
    text TEXT NOT NULL,
    category TEXT NOT NULL,
    sensitive INTEGER NOT NULL DEFAULT 0,
    always_on INTEGER NOT NULL DEFAULT 0,
    keywords TEXT NOT NULL DEFAULT '[]',
    expires_at TEXT,
    source TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used_at TEXT,
    use_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(user_id, key)
);
-- Names known to belong to a user's children, stored only as salted hashes, so a later
-- memory that mentions them ("picky eater named Maya") is blocked without keeping the name.
CREATE TABLE IF NOT EXISTS blocked_names (
    user_id TEXT NOT NULL,
    name_hash TEXT NOT NULL,
    PRIMARY KEY (user_id, name_hash)
);
-- Batch mode only: finished chats waiting for a result. batch_name is NULL until sent.
CREATE TABLE IF NOT EXISTS pending_chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    messages TEXT NOT NULL,
    queued_at TEXT NOT NULL,
    batch_name TEXT
);
-- Jobs sent and not yet cleaned up. Kept even if a forget empties a job, so it still gets
-- deleted at the provider.
CREATE TABLE IF NOT EXISTS batch_jobs (name TEXT PRIMARY KEY);
-- Tombstones hold only the key (never the content) so a forgotten fact
-- is not re-learned from the same conversation's extraction.
CREATE TABLE IF NOT EXISTS tombstones (
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,
    source TEXT,
    PRIMARY KEY (user_id, key, source)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: str = ":memory:", embedder=None):
        self.embedder = embedder  # optional, see embeddings.py
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA secure_delete = ON")  # overwrite deleted text on disk
        self._held = False
        self.db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add the embedding columns to databases made before they existed."""
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(memories)")}
        for col, kind in (("embedding", "BLOB"), ("embedding_model", "TEXT")):
            if col not in have:
                self.db.execute(f"ALTER TABLE memories ADD COLUMN {col} {kind}")
        self._commit()

    def vectors(self, user_id: str) -> dict[str, list[float]]:
        """key -> embedding of the memory text. Fills in any that are missing or from another model."""
        if not self.embedder:
            return {}
        q = "SELECT key, text, embedding, embedding_model FROM memories WHERE user_id=?"
        rows = self.db.execute(q, (user_id,)).fetchall()
        out = {r["key"]: array("f", r["embedding"]).tolist() for r in rows
               if r["embedding"] and r["embedding_model"] == self.embedder.name}
        missing = [r for r in rows if r["key"] not in out]
        if missing:
            for r, v in zip(missing, self.embedder.embed([r["text"] for r in missing])):
                self._save_vector(user_id, r["key"], v)
                out[r["key"]] = v
            self._commit()
        return out

    def _save_vector(self, user_id: str, key: str, vector: list[float] | None) -> None:
        blob, model = (array("f", vector).tobytes(), self.embedder.name) if vector else (None, None)
        self.db.execute("UPDATE memories SET embedding=?, embedding_model=? WHERE user_id=? AND key=?",
                        (blob, model, user_id, key))

    def _commit(self) -> None:
        if not self._held:
            self.db.commit()

    @contextmanager
    def transaction(self):
        """Hold the database write lock so several steps happen as one."""
        self.db.execute("BEGIN IMMEDIATE")
        self._held = True
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self._held = False

    # ---- batch queue -------------------------------------------------
    def queue_chat(self, user_id: str, conversation_id: str, started_at: str, messages: list[dict],
                   now: str | None = None) -> None:
        self.db.execute(
            "INSERT INTO pending_chats(user_id,conversation_id,started_at,messages,queued_at) VALUES (?,?,?,?,?)",
            (user_id, conversation_id, started_at, json.dumps(messages, ensure_ascii=False), now or _now()))
        self._commit()

    def discard_pending(self, user_id: str) -> int:
        cur = self.db.execute("DELETE FROM pending_chats WHERE user_id=?", (user_id,))
        self._commit()
        return cur.rowcount

    def pending_batches(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT name FROM batch_jobs")]

    def remove_batch(self, name: str) -> None:
        self.db.execute("DELETE FROM batch_jobs WHERE name=?", (name,))
        self._commit()

    def pending_rows(self, batch_name: str) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM pending_chats WHERE batch_name=? ORDER BY id",
                               (batch_name,)).fetchall()

    def pending_row(self, row_id: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM pending_chats WHERE id=?", (row_id,)).fetchone()

    def sendable(self) -> list[sqlite3.Row]:
        """The oldest waiting chat of each user who has nothing in flight."""
        return self.db.execute(
            """SELECT * FROM pending_chats WHERE id IN (
                 SELECT MIN(id) FROM pending_chats GROUP BY user_id HAVING COUNT(batch_name)=0)
               ORDER BY id""").fetchall()

    def mark_sent(self, row_ids: list[int], batch_name: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO batch_jobs(name) VALUES (?)", (batch_name,))
        self.db.executemany("UPDATE pending_chats SET batch_name=? WHERE id=?",
                            [(batch_name, i) for i in row_ids])
        self._commit()

    def release_pending(self, batch_name: str) -> None:
        self.db.execute("UPDATE pending_chats SET batch_name=NULL WHERE batch_name=?", (batch_name,))
        self._commit()

    def remove_pending(self, row_id: int) -> None:
        self.db.execute("DELETE FROM pending_chats WHERE id=?", (row_id,))
        self._commit()

    def expire_pending(self, queued_before: str) -> int:
        cur = self.db.execute("DELETE FROM pending_chats WHERE queued_at<?", (queued_before,))
        self._commit()
        return cur.rowcount

    # ---- reads -------------------------------------------------------
    def list(self, user_id: str) -> list[Memory]:
        rows = self.db.execute(
            "SELECT * FROM memories WHERE user_id=? ORDER BY id", (user_id,)
        ).fetchall()
        return [self._row(r) for r in rows]

    def get(self, user_id: str, key: str) -> Memory | None:
        r = self.db.execute(
            "SELECT * FROM memories WHERE user_id=? AND key=?", (user_id, key)
        ).fetchone()
        return self._row(r) if r else None

    def users(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT user_id FROM memories ORDER BY user_id")]

    # ---- writes ------------------------------------------------------
    def upsert(self, m: Memory, now: str | None = None) -> Memory:
        now = now or _now()
        self.db.execute(
            """INSERT INTO memories
               (user_id,key,text,category,sensitive,always_on,keywords,expires_at,source,created_at,updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(user_id,key) DO UPDATE SET
                 text=excluded.text, category=excluded.category, sensitive=excluded.sensitive,
                 always_on=excluded.always_on, keywords=excluded.keywords,
                 expires_at=excluded.expires_at, source=excluded.source,
                 updated_at=excluded.updated_at""",
            (m.user_id, m.key, m.text, m.category, int(m.sensitive), int(m.always_on),
             json.dumps(m.keywords), m.expires_at, m.source, now, now),
        )
        # Embed only the stored fact, never the transcript. Cleared if there is no model,
        # so an old vector can't outlive the text it was made from.
        self._save_vector(m.user_id, m.key, self.embedder.embed([m.text])[0] if self.embedder else None)
        self._commit()
        return self.get(m.user_id, m.key)  # type: ignore[return-value]

    def rename_key(self, user_id: str, old: str, new: str) -> None:
        """Move a memory to its canonical key. If both exist, keep the newer one."""
        a, b = self.get(user_id, old), self.get(user_id, new)
        if not a:
            return
        if b and (b.updated_at or "") >= (a.updated_at or ""):
            self.db.execute("DELETE FROM memories WHERE user_id=? AND key=?", (user_id, old))
        else:
            if b:
                self.db.execute("DELETE FROM memories WHERE user_id=? AND key=?", (user_id, new))
            self.db.execute("UPDATE memories SET key=? WHERE user_id=? AND key=?", (new, user_id, old))
        self._commit()

    @staticmethod
    def _name_hash(user_id: str, name: str) -> str:
        return hashlib.sha256(f"{user_id}:{name.lower()}".encode()).hexdigest()

    def block_names(self, user_id: str, names: set[str]) -> None:
        self.db.executemany("INSERT OR IGNORE INTO blocked_names(user_id,name_hash) VALUES (?,?)",
                            [(user_id, self._name_hash(user_id, n)) for n in names])
        self._commit()

    def mentions_blocked_name(self, user_id: str, text: str) -> bool:
        words = set(re.findall(r"\b[A-Z][a-z]{1,}\b", text))
        if not words:
            return False
        hashes = [self._name_hash(user_id, w) for w in words]
        q = f"SELECT 1 FROM blocked_names WHERE user_id=? AND name_hash IN ({','.join('?' * len(hashes))})"
        return self.db.execute(q, (user_id, *hashes)).fetchone() is not None

    def mark_used(self, user_id: str, keys: list[str], now: str | None = None) -> None:
        now = now or _now()
        self.db.executemany(
            "UPDATE memories SET last_used_at=?, use_count=use_count+1 WHERE user_id=? AND key=?",
            [(now, user_id, k) for k in keys])
        self._commit()

    def delete(self, user_id: str, key: str, source: str | None = None) -> bool:
        cur = self.db.execute("DELETE FROM memories WHERE user_id=? AND key=?", (user_id, key))
        if source:
            self.db.execute(
                "INSERT OR IGNORE INTO tombstones(user_id,key,source) VALUES (?,?,?)",
                (user_id, key, source),
            )
        self._commit()
        return cur.rowcount > 0

    def delete_by_id(self, user_id: str, memory_id: int) -> bool:
        self.discard_pending(user_id)  # a waiting chat must not bring it back
        cur = self.db.execute("DELETE FROM memories WHERE user_id=? AND id=?", (user_id, memory_id))
        self._commit()
        return cur.rowcount > 0

    def delete_all(self, user_id: str) -> int:
        self.discard_pending(user_id)
        cur = self.db.execute("DELETE FROM memories WHERE user_id=?", (user_id,))
        self.db.execute("DELETE FROM tombstones WHERE user_id=?", (user_id,))
        self.db.execute("DELETE FROM blocked_names WHERE user_id=?", (user_id,))
        self._commit()
        return cur.rowcount

    def is_tombstoned(self, user_id: str, key: str, source: str | None) -> bool:
        return self.db.execute(
            "SELECT 1 FROM tombstones WHERE user_id=? AND key=? AND source=?",
            (user_id, key, source),
        ).fetchone() is not None

    @staticmethod
    def _row(r: sqlite3.Row) -> Memory:
        return Memory(
            id=r["id"], user_id=r["user_id"], key=r["key"], text=r["text"],
            category=r["category"], sensitive=bool(r["sensitive"]),
            always_on=bool(r["always_on"]), keywords=json.loads(r["keywords"]),
            expires_at=r["expires_at"], source=r["source"],
            created_at=r["created_at"], updated_at=r["updated_at"],
            last_used_at=r["last_used_at"], use_count=r["use_count"],
        )
