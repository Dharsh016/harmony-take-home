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


# ---------- provider errors (no network: _request is faked) ---------------------------

import pytest

from memory.extractors import llm as llm_mod


def test_gemini_skips_retired_model_ids(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-123")
    monkeypatch.delenv("HARMONY_MODEL", raising=False)
    tried = []

    def fake_request(url, headers, body, provider):
        tried.append(url)
        if llm_mod.GEMINI_DEFAULTS[0] in url:
            raise llm_mod.LLMHTTPError("Gemini", 404, '{"error": {"message": "model not found"}}')
        return {"candidates": [{"content": {"parts": [{"text": '{"ops": []}'}]}}]}

    monkeypatch.setattr(llm_mod, "_request", fake_request)
    fn = llm_mod.gemini_fn()
    assert fn("s", "u") == '{"ops": []}'
    assert fn.model == llm_mod.GEMINI_DEFAULTS[1]
    fn("s", "u")
    assert len(tried) == 3  # remembers the working model


def test_gemini_auto_picks_from_model_list(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("HARMONY_MODEL", raising=False)

    def fake_request(url, headers, body, provider):
        if url.endswith("/models?pageSize=200"):
            return {"models": [
                {"name": "models/gemini-9-pro", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-9-flash-lite-preview", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-9-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/embedding-9", "supportedGenerationMethods": ["embedContent"]}]}
        if "gemini-9-flash-lite:" in url:
            return {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}
        raise llm_mod.LLMHTTPError("Gemini", 404, "gone")

    monkeypatch.setattr(llm_mod, "_request", fake_request)
    fn = llm_mod.gemini_fn()
    fn("s", "u")
    assert fn.model == "gemini-9-flash-lite"


def test_fatal_api_error_falls_back_once_and_hides_key(monkeypatch, capsys):
    calls = []

    def bad(system, user):
        calls.append(1)
        raise llm_mod.LLMHTTPError("Gemini", 401, '{"error": {"message": "API key not valid"}}')

    ex = LLMExtractor(bad)
    r1 = ex.extract(conv("I moved to Pune last week"), [])
    r2 = ex.extract(conv("I live in Goa"), [])
    assert any(o.key == "home_city" for o in r1.ops) and any(o.key == "home_city" for o in r2.ops)
    assert len(calls) == 1 and ex.disabled  # stops calling a broken API
    err = capsys.readouterr().err
    assert "Gemini API error 401: API key not valid" in err and "secret" not in err


# ---------- rate limits (429) ---------------------------------------------------------

GEMINI_429 = json.dumps({"error": {"code": 429, "message": "You exceeded your current quota.", "details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}]}})
GEMINI_429_DAILY = GEMINI_429.replace("PerMinute", "PerDay")
OK = json.dumps({"ops": [{"op": "add", "key": "home_city", "text": "Lives in Pune"}]})


def scripted(*replies):
    it = iter(replies)

    def fn(system, user):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return fn


def test_429_waits_for_the_requested_delay_then_succeeds():
    slept = []
    ex = LLMExtractor(scripted(llm_mod.LLMHTTPError("Gemini", 429, GEMINI_429), OK), sleeper=slept.append)
    res = ex.extract(conv("I moved to Pune"), [])
    assert slept == [37.5] and ex.fallbacks == 0
    assert res.ops[0].text == "Lives in Pune"


def test_429_without_delay_backs_off_exponentially():
    slept = []
    err = lambda: llm_mod.LLMHTTPError("Gemini", 429, "{}")
    ex = LLMExtractor(scripted(err(), err(), llm_mod.LLMHTTPError("Gemini", 503, "{}"), OK), sleeper=slept.append)
    ex.extract(conv("hi"), [])
    assert slept == [2.5, 4.5, 8.5]


def test_429_after_all_retries_falls_back_to_rules_but_keeps_llm_on():
    slept = []
    ex = LLMExtractor(scripted(*[llm_mod.LLMHTTPError("Gemini", 429, GEMINI_429)] * 3, OK),
                      rate_retries=2, sleeper=slept.append)
    res = ex.extract(conv("I moved to Goa last week"), [])
    assert len(slept) == 2 and ex.fallbacks == 1 and not ex.disabled
    assert any(o.key == "home_city" for o in res.ops)  # rules did it
    assert ex.extract(conv("x"), []).ops[0].text == "Lives in Pune"  # next chat uses the LLM again


def test_daily_quota_is_not_retried():
    slept = []
    ex = LLMExtractor(scripted(llm_mod.LLMHTTPError("Gemini", 429, GEMINI_429_DAILY)), sleeper=slept.append)
    ex.extract(conv("I moved to Goa"), [])
    assert slept == [] and ex.disabled


def test_sleep_option_paces_calls():
    slept = []
    ex = LLMExtractor(scripted(OK, OK), sleep=5.0, sleeper=slept.append)
    ex.extract(conv("a"), [])
    ex.extract(conv("b"), [])
    assert len(slept) == 1 and 4.5 < slept[0] <= 5.0
