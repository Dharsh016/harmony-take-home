"""Batch mode with a fake batch client: nothing here touches the network."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from memory.batch import BatchFailed, GeminiBatchClient, flush
from memory.extractors.llm import LLMExtractor
from memory.schema import Conversation, Memory, Message
from memory.service import MemoryService
from memory.store import MemoryStore


def reply(key, text):
    return json.dumps({"ops": [{"op": "add", "key": key, "text": text, "category": "profile"}]})


class FakeBatch:
    def __init__(self, answer=reply("job_search", "Looking for a new job")):
        self.answer, self.done, self.fail = answer, False, False
        self.jobs, self.deleted = [], []

    def submit(self, requests):
        self.jobs.append(requests)
        return f"batches/{len(self.jobs)}"

    def poll(self, name, ids):
        if self.fail:
            raise BatchFailed("BATCH_STATE_FAILED")
        return {i: self.answer for i in ids} if self.done else None

    def delete(self, name):
        self.deleted.append(name)


def service():
    def never(system, user):
        raise AssertionError("batch mode must not call the model when a chat ends")
    return MemoryService(MemoryStore(), LLMExtractor(never), batch=True)


def chat(svc, *said, cid="c1", user="u"):
    conv = Conversation(cid, user, "2026-11-01T10:00:00+00:00", [Message("user", t) for t in said])
    session, _ = svc.start_conversation(user, cid, said[0])
    for t in said:
        svc.on_user_message(session, t)
    return svc.end_conversation(conv, session)


def waiting(svc):
    return svc.store.db.execute("SELECT COUNT(*) FROM pending_chats").fetchone()[0]


def stored(svc, user="u"):
    return [m.key for m in svc.store.list(user)]


def forget(svc, message, user="u"):
    session, _ = svc.start_conversation(user, "later", "")
    return svc.on_user_message(session, message)


def test_queue_submit_apply_then_transcript_is_gone():
    svc, client = service(), FakeBatch()
    chat(svc, "I'm looking for a new job")
    assert stored(svc) == [] and waiting(svc) == 1
    assert flush(svc, client)["submitted"] == 1
    assert flush(svc, client)["applied"] == 0 and stored(svc) == []  # still running
    client.done = True
    assert flush(svc, client)["applied"] == 1
    assert stored(svc) == ["job_search"] and waiting(svc) == 0 and client.deleted == ["batches/1"]


@pytest.mark.parametrize("when", ["before sending", "while the batch runs"])
@pytest.mark.parametrize("words", ["forget that", "forget what I told you about my job search"])
def test_forget_before_batch_finishes(when, words):
    svc, client = service(), FakeBatch()
    chat(svc, "I'm looking for a new job")
    if when == "while the batch runs":
        flush(svc, client)
    forget(svc, words)
    assert waiting(svc) == 0  # at once, without waiting for any batch
    client.done = True
    flush(svc, client)
    flush(svc, client)
    assert stored(svc) == []
    # a job that was already sent is still removed from the provider
    assert client.deleted == (["batches/1"] if when == "while the batch runs" else [])


def test_deleting_in_the_ui_also_cancels_and_other_users_are_untouched():
    svc, client = service(), FakeBatch()
    old = svc.store.upsert(Memory(user_id="u", key="home_city", text="Lives in Pune"))
    chat(svc, "I'm looking for a new job")
    chat(svc, "I'm looking for a new job", cid="c2", user="other")
    flush(svc, client)
    svc.store.delete_by_id("u", old.id)
    client.done = True
    flush(svc, client)
    assert stored(svc) == [] and stored(svc, "other") == ["job_search"]


def test_forget_during_upload_stays_forgotten():
    svc = service()

    class ForgetsMidUpload(FakeBatch):
        def submit(self, requests):
            forget(svc, "forget that")
            return super().submit(requests)

    client = ForgetsMidUpload()
    chat(svc, "I'm looking for a new job")
    flush(svc, client)
    client.done = True
    flush(svc, client)
    assert stored(svc) == [] and waiting(svc) == 0


@pytest.mark.parametrize("said", ["don't save anything from this chat", "forget that",
                                  "this is Emiko, Kenji's wife"])
def test_chats_we_must_not_learn_from_are_never_kept(said):
    svc = service()
    chat(svc, "I'm looking for a new job", said)
    assert waiting(svc) == 0


def test_one_chat_per_user_per_batch_in_order():
    svc, client = service(), FakeBatch()
    chat(svc, "first")
    chat(svc, "second", cid="c2")
    assert flush(svc, client)["submitted"] == 1
    assert flush(svc, client)["submitted"] == 0  # one already in flight
    client.done = True
    report = flush(svc, client)
    assert report["applied"] == 1 and report["submitted"] == 1
    assert "Looking for a new job" in client.jobs[1][0][2]  # second prompt sees the first result


def test_failed_batch_is_resent_and_old_chats_are_dropped():
    svc, client = service(), FakeBatch()
    chat(svc, "I'm looking for a new job")
    flush(svc, client)
    client.fail = True
    assert flush(svc, client)["submitted"] == 1 and len(client.jobs) == 2
    later = datetime.now(timezone.utc) + timedelta(hours=49)
    assert flush(svc, FakeBatch(), now=later)["expired"] == 1 and waiting(svc) == 0


def test_policy_still_applies_to_batch_results():
    svc = service()
    client = FakeBatch(reply("health", "Has diabetes"))
    chat(svc, "I have diabetes")
    flush(svc, client)
    client.done = True
    flush(svc, client)
    assert stored(svc) == []


@pytest.mark.parametrize("shape", ["response", "dest"])
def test_gemini_client_reads_both_response_shapes(monkeypatch, shape):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    client = GeminiBatchClient()
    items = [{"metadata": {"key": "1"}, "response": {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}},
             {"error": {"code": 500}}]
    job = ({"metadata": {"state": "BATCH_STATE_SUCCEEDED"}, "response": {"inlinedResponses": {"inlinedResponses": items}}}
           if shape == "response" else {"state": "JOB_STATE_SUCCEEDED", "dest": {"inlinedResponses": items}})
    client._http = lambda url, body=None: job
    assert client.poll("batches/1", ["1", "2"]) == {"1": "x", "2": None}
    client._http = lambda url, body=None: {"metadata": {"state": "BATCH_STATE_RUNNING"}}
    assert client.poll("batches/1", ["1"]) is None
