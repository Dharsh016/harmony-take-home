"""SQLite-backed memory store.

One server-side store keyed by user_id, so phone and laptop see the same memories.
Deletes are hard deletes. We never store raw transcripts, so a deleted fact is gone
everywhere as soon as the call returns.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from array import array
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
        self.db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add the embedding columns to databases made before they existed."""
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(memories)")}
        for col, kind in (("embedding", "BLOB"), ("embedding_model", "TEXT")):
            if col not in have:
                self.db.execute(f"ALTER TABLE memories ADD COLUMN {col} {kind}")
        self.db.commit()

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
            self.db.commit()
        return out

    def _save_vector(self, user_id: str, key: str, vector: list[float] | None) -> None:
        blob, model = (array("f", vector).tobytes(), self.embedder.name) if vector else (None, None)
        self.db.execute("UPDATE memories SET embedding=?, embedding_model=? WHERE user_id=? AND key=?",
                        (blob, model, user_id, key))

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
        self.db.commit()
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
        self.db.commit()

    @staticmethod
    def _name_hash(user_id: str, name: str) -> str:
        return hashlib.sha256(f"{user_id}:{name.lower()}".encode()).hexdigest()

    def block_names(self, user_id: str, names: set[str]) -> None:
        self.db.executemany("INSERT OR IGNORE INTO blocked_names(user_id,name_hash) VALUES (?,?)",
                            [(user_id, self._name_hash(user_id, n)) for n in names])
        self.db.commit()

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
        self.db.commit()

    def delete(self, user_id: str, key: str, source: str | None = None) -> bool:
        cur = self.db.execute("DELETE FROM memories WHERE user_id=? AND key=?", (user_id, key))
        if source:
            self.db.execute(
                "INSERT OR IGNORE INTO tombstones(user_id,key,source) VALUES (?,?,?)",
                (user_id, key, source),
            )
        self.db.commit()
        return cur.rowcount > 0

    def delete_by_id(self, user_id: str, memory_id: int) -> bool:
        cur = self.db.execute("DELETE FROM memories WHERE user_id=? AND id=?", (user_id, memory_id))
        self.db.commit()
        return cur.rowcount > 0

    def delete_all(self, user_id: str) -> int:
        cur = self.db.execute("DELETE FROM memories WHERE user_id=?", (user_id,))
        self.db.execute("DELETE FROM tombstones WHERE user_id=?", (user_id,))
        self.db.execute("DELETE FROM blocked_names WHERE user_id=?", (user_id,))
        self.db.commit()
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
