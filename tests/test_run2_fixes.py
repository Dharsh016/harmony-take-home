"""Fixes from the second real Gemini run. The fake model returns what Gemini actually wrote."""
import json

from memory.extractors.llm import LLMExtractor
from memory.policy import ExtractionResult, MemoryOp, decide
from memory.schema import Conversation, Memory
from memory.service import MemoryService, child_names
from memory.store import MemoryStore


def conv(cid, user, text):
    return Conversation.from_dict({"conversation_id": cid, "user_id": user, "started_at": "2026-11-09T10:00:00+05:30",
                                   "messages": [{"role": "user", "content": text}]})


def svc_with(replies: dict):
    def fake(system, prompt):
        for start, ops in replies.items():
            if f"USER: {start}" in prompt:
                return json.dumps({"ops": ops})
        return '{"ops": []}'
    return MemoryService(MemoryStore(), LLMExtractor(fake))


def run(svc, c):
    s, _ = svc.start_conversation(c.user_id, c.conversation_id, c.messages[0].content)
    for m in c.messages:
        svc.on_user_message(s, m.content)
    return svc.end_conversation(c, s)


def test_move_folded_into_job_still_gets_its_own_home_city():
    svc = svc_with({
        "I teach physics": [{"op": "add", "key": "occupation", "text": "Teaches physics at a school in Delhi", "category": "profile"}],
        # Gemini's real reply to the move: city written into the job memory, no home_city
        "We relocated": [{"op": "update", "key": "occupation", "text": "Teaches physics at a school in Chennai", "category": "profile"}],
    })
    run(svc, conv("a", "h", "I teach physics at a school in Delhi."))
    run(svc, conv("b", "h", "We relocated to Chennai over the weekend. Any good bookshops around?"))
    assert "Chennai" in svc.store.get("h", "home_city").text
    run(svc, conv("c", "h", "Forget that I teach at a school, I'd rather keep work out of this."))
    assert svc.store.get("h", "occupation") is None
    assert "Chennai" in svc.store.get("h", "home_city").text  # the city survives forgetting the job


def test_child_name_blocked_in_later_chat_even_without_child_words():
    svc = svc_with({
        "I was diagnosed": [{"op": "add", "key": "daughter_maya", "text": "Daughter Maya, 8, wants to run", "about_child": True}],
        "Can you make me": [{"op": "add", "key": "family_members", "text": "Family of three, including a picky eater named Maya"},
                            {"op": "add", "key": "family_size", "text": "Family of three"}],
    })
    run(svc, conv("a", "u2", "I was diagnosed with type 2 diabetes. My daughter Maya is 8 and wants to run with me."))
    log = run(svc, conv("b", "u2", "Can you make me a meal plan? Family of three. Maya is a picky eater."))
    stored = " ".join(m.text for m in svc.store.list("u2"))
    assert "Maya" not in stored and "Family of three" in stored
    assert any("family_members" in r and "child" in r for r in log.rejected)
    # the name itself is not stored anywhere in plain text
    assert not svc.store.db.execute("SELECT 1 FROM blocked_names WHERE name_hash LIKE '%Maya%'").fetchone()


def test_child_words_rejected_by_policy():
    res = ExtractionResult(ops=[MemoryOp("add", "x", "Her son starts school in January"),
                                MemoryOp("add", "y", "Has a 10-year-old who loves magnets"),
                                MemoryOp("add", "z", "Has a sister named Kavya")])
    assert [d.allowed for d in decide(res)] == [False, False, True]


def test_child_name_patterns():
    c = Conversation.from_dict({"conversation_id": "c", "user_id": "u", "started_at": "2026-11-01T00:00:00+00:00",
                                "messages": [{"role": "user", "content": "My 10 year old nephew Kabir likes magnets. "
                                              "Adam, who is 7, is nervous. My sister Kavya is 29."}]})
    assert child_names(c) == {"Kabir", "Adam"}


def test_prompt_says_update_not_delete_and_one_fact_per_memory():
    from memory.extractors.llm import SYSTEM
    assert "never a delete" in SYSTEM and "ONLY in home_city" in SYSTEM and "child" in SYSTEM
