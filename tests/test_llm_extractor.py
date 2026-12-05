"""LLM extractor hardening, tested with fake models (no network)."""
import json

from memory.extractors.llm import LLMExtractor, _parse, normalise_op
from memory.schema import Conversation, Memory


def conv(*user_msgs):
    return Conversation.from_dict({"conversation_id": "c", "user_id": "u",
                                   "started_at": "2026-11-01T10:00:00+00:00",
                                   "messages": [{"role": "user", "content": m} for m in user_msgs]})


def test_parse_handles_fences_prose_and_trailing_commas():
    assert _parse('```json\n{"ops": [{"op": "add",}],}\n```')["ops"][0]["op"] == "add"
    assert _parse('Sure! Here it is: [{"op":"delete","key":"x"}] hope that helps')["ops"][0]["key"] == "x"


def test_normalise_fixes_types_and_rejects_junk():
    op = normalise_op({"op": "ADD", "key": "Home City!", "text": "Lives in Pune", "category": "Location",
                       "keywords": "near, local", "sensitive": "false", "expires_at": "not a date"}, set())
    assert (op.op, op.key, op.category, op.keywords, op.sensitive, op.expires_at) == \
        ("add", "home_city", "profile", ["near", "local"], False, None)
    assert normalise_op({"op": "add", "key": "x", "text": ""}, set()) is None
    assert normalise_op({"op": "merge", "key": "x", "text": "y"}, set()) is None
    assert normalise_op("garbage", set()) is None
    # add on an existing key becomes an update, update on a new key becomes an add
    assert normalise_op({"op": "add", "key": "a", "text": "t"}, {"a"}).op == "update"
    assert normalise_op({"op": "update", "key": "b", "text": "t"}, {"a"}).op == "add"


def test_retries_once_on_bad_json():
    replies = iter(["I think the user likes km", json.dumps({"ops": [
        {"op": "add", "key": "distance_unit", "text": "Uses km", "always_on": True}]})])
    calls = []

    def fake(system, user):
        calls.append(user)
        return next(replies)

    res = LLMExtractor(fake).extract(conv("use km please"), [])
    assert len(calls) == 2 and "not valid JSON" in calls[1]
    assert res.ops[0].key == "distance_unit"


def test_falls_back_to_rules_when_model_fails():
    def broken(system, user):
        raise TimeoutError("network down")

    ex = LLMExtractor(broken)
    res = ex.extract(conv("I moved to Pune last week"), [])
    assert "TimeoutError" in ex.last_error
    assert any(o.key == "home_city" for o in res.ops)  # rule extractor did the work


def test_delete_with_unknown_key_maps_to_stored_memory():
    fake = lambda s, u: json.dumps({"ops": [{"op": "delete", "key": "job_hunt", "reason": "forget my job search"}]})
    existing = [Memory("u", "job_search", "Looking for a new job", keywords=["job", "career"]),
                Memory("u", "diet", "Is vegetarian")]
    res = LLMExtractor(fake).extract(conv("forget my job search"), existing)
    assert [(o.op, o.key) for o in res.ops] == [("delete", "job_search")]


def test_code_side_opt_out_and_other_speaker_checks():
    fake = lambda s, u: json.dumps({"opt_out": False, "speaker_is_owner": True,
                                    "ops": [{"op": "add", "key": "k", "text": "t"}]})
    assert LLMExtractor(fake).extract(conv("please don't save anything from this chat"), []).opt_out
    assert not LLMExtractor(fake).extract(conv("hi, this is Ana, Raj's wife, using his account"), []).speaker_is_owner
