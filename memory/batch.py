"""Batch mode: queue finished chats, send them together through the Gemini Batch API (half
price), apply the results later. Run `flush` on a schedule (e.g. hourly).

Forget never waits for a batch. It deletes the stored memory at once and also throws away all
of that user's waiting chats (store.discard_pending), so a late result has nowhere to land.

Docs: https://ai.google.dev/gemini-api/docs/batch-api
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone

from .extractors.llm import (GEMINI_BASE, GEMINI_DEFAULTS, SYSTEM, ExtractionError, LLMExtractor,
                             _parse, _request)
from .schema import Conversation, Message
from .service import MemoryService

MAX_AGE = timedelta(hours=48)  # Google expires batches after 48 h; we keep a chat no longer
MAX_PER_BATCH = 500  # inline requests must stay under 20 MB


class BatchFailed(RuntimeError):
    """The job ended without results (failed, cancelled or expired)."""


class GeminiBatchClient:
    """Not yet run against the real API. Google's own pages show two response shapes; both are read."""

    def __init__(self, model: str | None = None):
        self.key = os.environ["GEMINI_API_KEY"]
        self.model = model or os.environ.get("HARMONY_MODEL") or GEMINI_DEFAULTS[0]

    def _http(self, url: str, body: dict | None = None) -> dict:
        return _request(url, {"x-goog-api-key": self.key, "content-type": "application/json"}, body, "Gemini")

    def submit(self, requests: list[tuple[str, str, str]]) -> str:
        """requests: (id, system, user). Returns the job name, "batches/..."."""
        items = [{"metadata": {"key": key},
                  "request": {"systemInstruction": {"parts": [{"text": system}]},
                              "contents": [{"role": "user", "parts": [{"text": user}]}],
                              "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}}
                 for key, system, user in requests]
        out = self._http(f"{GEMINI_BASE}/models/{self.model}:batchGenerateContent",
                         {"batch": {"display_name": "harmony-memory",
                                    "input_config": {"requests": {"requests": items}}}})
        return out["name"]

    def poll(self, name: str, ids: list[str]) -> dict[str, str | None] | None:
        """None while running; else id -> reply text (None if that one request failed)."""
        job = self._http(f"{GEMINI_BASE}/{name}")
        state = str(job.get("metadata", {}).get("state") or job.get("state") or "")
        if state.endswith(("FAILED", "CANCELLED", "EXPIRED")):
            raise BatchFailed(state)
        if not state.endswith("SUCCEEDED"):
            return None
        items = ((job.get("response") or {}).get("inlinedResponses")
                 or (job.get("dest") or {}).get("inlinedResponses"))
        if isinstance(items, dict):
            items = items.get("inlinedResponses")
        if items is None:
            raise BatchFailed("succeeded but no inline responses found")
        out: dict[str, str | None] = {}
        for i, item in enumerate(items):  # responses come back in request order
            key = (item.get("metadata") or {}).get("key") or (ids[i] if i < len(ids) else None)
            try:
                out[key] = item["response"]["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError, TypeError):
                out[key] = None
        return out

    def delete(self, name: str) -> None:
        """Remove the finished job (and the chats in it) from Google's side."""
        import urllib.request
        req = urllib.request.Request(f"{GEMINI_BASE}/{name}", headers={"x-goog-api-key": self.key},
                                     method="DELETE")
        urllib.request.urlopen(req, timeout=60).close()


def _conversation(row) -> Conversation:
    return Conversation(row["conversation_id"], row["user_id"], row["started_at"],
                        [Message(**m) for m in json.loads(row["messages"])])


def _clean_up(store, client, name: str) -> None:
    try:
        client.delete(name)
        store.remove_batch(name)
    except Exception as e:  # stays listed, so the next run tries again
        print(f"[memory] could not delete {name} at the provider: {e}", file=sys.stderr)


def flush(svc: MemoryService, client, now: datetime | None = None) -> dict:
    """One scheduled run: apply finished jobs, then send what is waiting."""
    store, now = svc.store, now or datetime.now(timezone.utc)
    extractor = LLMExtractor(lambda s, u: "")  # used only to build prompts and read replies
    report = {"applied": 0, "submitted": 0, "expired": store.expire_pending((now - MAX_AGE).isoformat())}

    for name in store.pending_batches():
        ids = [str(r["id"]) for r in store.pending_rows(name)]
        try:
            replies = client.poll(name, ids)
        except BatchFailed as e:
            print(f"[memory] batch {name} failed ({e}); will resend", file=sys.stderr)
            store.release_pending(name)
            _clean_up(store, client, name)
            continue
        except Exception as e:  # network or API trouble: try again next run
            print(f"[memory] could not check {name}: {e}", file=sys.stderr)
            continue
        if replies is None:
            continue
        for row_id in ids:
            # One locked step: a forget either removes the chat first, or deletes after we write.
            with store.transaction():
                row = store.pending_row(int(row_id))
                if not row:
                    continue  # forgotten while the batch was running: ignore the result
                conv = _conversation(row)
                existing = store.list(conv.user_id)
                try:
                    result = extractor.interpret(_parse(replies.get(row_id) or ""), conv, existing)
                except (ExtractionError, AttributeError, TypeError):
                    result = extractor.fallback.extract(conv, existing)
                svc.apply(conv, result, existing)
                store.remove_pending(row["id"])
                report["applied"] += 1
        _clean_up(store, client, name)

    # One chat per user per job, oldest first, so each prompt sees the previous chat's result.
    rows = store.sendable()[:MAX_PER_BATCH]
    if rows:
        requests = []
        for row in rows:
            conv = _conversation(row)
            requests.append((str(row["id"]), SYSTEM, extractor.build_prompt(conv, store.list(conv.user_id))))
        name = client.submit(requests)
        # A forget during the upload has already removed its row, so this marks only survivors.
        store.mark_sent([r["id"] for r in rows], name)
        report["submitted"] = len(rows)
    return report
