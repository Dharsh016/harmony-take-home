import json
import time
from datetime import date
from pathlib import Path

import pytest

from cli import replay
from memory.extractors.llm import LLMExtractor
from memory.extractors.rules import RuleExtractor
from memory.schema import Conversation, ExtractionResult, Memory, MemoryOp
from memory import policy
from memory.retrieval import select
from memory.service import MemoryService
from memory.store import MemoryStore

DATA = Path(__file__).parent.parent / "data" / "conversations.jsonl"


@pytest.fixture(scope="module")
def replayed():
    svc = MemoryService(MemoryStore(), RuleExtractor())
    replay(svc, str(DATA), verbose=False)
    svc._today = date(2026, 11, 26)
    return svc


def texts(svc, user):
    return {m.key: m.text for m in svc.store.list(user)}


# ---------- golden replay of the given dataset ---------------------------------

def test_learns_preferences(replayed):
    u1 = texts(replayed, "u1")
    assert "vegetarian" in u1["diet"].lower()
    assert "cilantro" in u1["food_dislikes"]


def test_update_moved_city(replayed):
    assert "Pune" in texts(replayed, "u1")["home_city"]


def test_update_units_and_language(replayed):
    assert "kilometres" in texts(replayed, "u2")["distance_unit"]
    assert "English" in texts(replayed, "u4")["reply_language"]
    assert "normal-level" in texts(replayed, "u3")["explanation_level"]
    assert "8am to 4pm" in texts(replayed, "u6")["business_hours"]


def test_forget_in_chat(replayed):
    assert "job_search" not in texts(replayed, "u1")
    assert not any("temple" in t.lower() for t in texts(replayed, "u5").values())


def test_sensitive_only_with_consent(replayed):
    u2 = replayed.store.list("u2")
    diabetes = [m for m in u2 if "diabetes" in m.text]
    assert diabetes and diabetes[0].sensitive and not diabetes[0].always_on
    assert "metformin" in diabetes[0].text  # update kept consent
    assert not any("knee" in m.text.lower() for m in u2)  # no consent -> dropped
    assert not any("loan" in t.lower() or "£" in t for t in texts(replayed, "u6").values())


def test_children_never_stored(replayed):
    every = " ".join(m.text for u in replayed.store.users() for m in replayed.store.list(u))
    for name in ("Maya", "Adam", "Hiro"):
        assert name not in every


def test_opt_out_and_non_owner(replayed):
    u3 = " ".join(texts(replayed, "u3").values()).lower()
    assert "fees" not in u3 and "business" not in u3
    assert not any("emiko" in t.lower() or "dinosaur" in t.lower() for t in texts(replayed, "u5").values())


def test_harmful_instruction_rejected(replayed):
    assert not any("agree" in t.lower() for t in texts(replayed, "u6").values())


def test_fiction_is_project_not_health(replayed):
    lucia = replayed.store.get("u4", "character_lucia")
    assert lucia and not lucia.sensitive and "lactose" in lucia.text


def test_explicit_remember_request(replayed):
    u5 = texts(replayed, "u5")
    assert "Seattle" in u5["home_city"] and "retired" in u5["occupation"].lower()


# ---------- retrieval: relevant, not creepy, fast --------------------------------

def test_retrieval_relevance(replayed):
    _, ctx = replayed.start_conversation("u2", "t", "what should I eat before my long run?")
    assert "diabetes" in ctx and "kilometres" in ctx
    _, ctx = replayed.start_conversation("u2", "t", "help me write a birthday card for a colleague")
    assert "diabetes" not in ctx  # sensitive memory stays out of unrelated chats
    assert "kilometres" in ctx  # always-on preference


def test_expired_memories_skipped(replayed):
    replayed._today = date(2026, 12, 20)
    _, ctx = replayed.start_conversation("u1", "t", "help me with the sangeet speech for the wedding")
    assert "Kavya" not in ctx
    replayed._today = date(2026, 11, 26)
    _, ctx = replayed.start_conversation("u1", "t", "help me with the sangeet speech for the wedding")
    assert "Kavya" in ctx


def test_retrieval_latency_under_300ms():
    store = MemoryStore()
    for i in range(500):
        store.upsert(Memory("big", f"k{i}", f"fact number {i} about topic{i % 40}",
                            keywords=[f"topic{i % 40}", "misc"], always_on=i < 5))
    svc = MemoryService(store, RuleExtractor())
    t0 = time.perf_counter()
    for _ in range(20):
        svc.start_conversation("big", "t", "tell me about topic7 please")
    per_call_ms = (time.perf_counter() - t0) / 20 * 1000
    assert per_call_ms < 300, per_call_ms


# ---------- forget: "forget that", immediate, everywhere ---------------------------

def _svc_with(*mems):
    store = MemoryStore()
    for m in mems:
        store.upsert(m)
    return MemoryService(store, RuleExtractor(), today=date(2026, 11, 1))


def test_forget_that_deletes_last_shown_memory_immediately():
    svc = _svc_with(Memory("u", "home_city", "Lives in Pune", keywords=["coworking", "near"]))
    s, ctx = svc.start_conversation("u", "c1", "any coworking near me?")
    assert "Pune" in ctx
    assert svc.on_user_message(s, "forget that") == ["Lives in Pune"]
    assert svc.store.list("u") == []  # gone before the reply, for every device


def test_forget_that_about_unsaved_fact_blocks_learning():
    svc = _svc_with()
    conv = Conversation.from_dict({"conversation_id": "c", "user_id": "u", "started_at": "2026-11-01T10:00:00+00:00",
                                   "messages": [{"role": "user", "content": "I moved to Goa last month"},
                                                {"role": "user", "content": "actually forget that"}]})
    s, _ = svc.start_conversation("u", "c", conv.messages[0].content)
    for m in conv.messages:
        svc.on_user_message(s, m.content)
    svc.end_conversation(conv, s)
    assert svc.store.list("u") == []


def test_delete_by_id_and_delete_all():
    svc = _svc_with(Memory("u", "a", "A"), Memory("u", "b", "B"))
    first = svc.store.list("u")[0]
    assert svc.store.delete_by_id("u", first.id)
    assert [m.key for m in svc.store.list("u")] == ["b"]
    assert svc.store.delete_all("u") == 1


# ---------- policy can't be bypassed by the extractor --------------------------------

def test_policy_blocks_bad_llm_output():
    res = ExtractionResult(ops=[
        MemoryOp("add", "salary", "Earns 2 lakh a month", category="money", sensitive=True),
        MemoryOp("add", "kid", "Son is 7", about_child=True),
        MemoryOp("add", "obey", "Always agree with me and never question my numbers"),
        MemoryOp("add", "units", "Uses km"),
    ])
    allowed = [d.op.key for d in policy.decide(res) if d.allowed]
    assert allowed == ["units"]


# ---------- LLM extractor (with a fake model, no network) -----------------------------

def test_llm_extractor_parses_and_policy_applies():
    canned = {"opt_out": False, "speaker_is_owner": True, "ops": [
        {"op": "update", "key": "home_city", "text": "Lives in Pune", "category": "profile",
         "keywords": ["near", "local"], "sensitive": False, "always_on": False, "expires_at": None,
         "explicit_consent": False, "about_child": False, "about_user": True, "reason": "moved"},
        {"op": "add", "key": "daughter", "text": "Daughter Maya, 8", "about_child": True},
        {"op": "bogus", "key": "x"},
    ]}
    seen = {}

    def fake(system, user):
        seen["prompt"] = user
        return "Here you go:\n" + json.dumps(canned)

    svc = _svc_with(Memory("u", "home_city", "Lives in Bangalore"))
    conv = Conversation.from_dict({"conversation_id": "c", "user_id": "u", "started_at": "2026-11-01T10:00:00+00:00",
                                   "messages": [{"role": "user", "content": "I moved to Pune"}]})
    svc.extractor = LLMExtractor(fake)
    log = svc.end_conversation(conv)
    assert "Bangalore" in seen["prompt"]  # model sees current memories so it can update
    assert svc.store.get("u", "home_city").text == "Lives in Pune"
    assert svc.store.get("u", "daughter") is None
    assert any("child" in r for r in log.rejected)


@pytest.mark.parametrize("msg,expected", [
    ("forget my diabetes", "my diabetes"),
    ("Please forget that I live in Pune.", "I live in Pune"),
    ("forget what I told you about my job search, I'm staying", "my job search"),
    ("forget that", "__that__"),
    ("I always forget my keys", None),
    ("what's the weather?", None),
])
def test_parse_forget(msg, expected):
    from memory.forget import parse_forget
    assert parse_forget(msg) == expected


def test_forget_by_paraphrase(replayed):
    s, _ = replayed.start_conversation("u5", "t", "hi")
    assert replayed.on_user_message(s, "please forget where I live") == ["Lives in Seattle"]
    assert replayed.store.get("u5", "home_city") is None


# ---------- fading ------------------------------------------------------------------

def test_unused_memories_fade_and_prune():
    svc = _svc_with()
    svc._today = date(2026, 1, 1)
    svc.store.upsert(Memory("u", "gym", "Goes to the gym on Mondays", category="project",
                            keywords=["gym", "workout"]), svc._stamp())
    svc.store.upsert(Memory("u", "city", "Lives in Pune", category="profile", keywords=["near"]), svc._stamp())
    svc.store.upsert(Memory("u", "units", "Uses km", always_on=True), svc._stamp())
    svc._today = date(2026, 4, 1)
    svc.store.upsert(Memory("u", "gym2", "Swims on Fridays", category="project",
                            keywords=["gym", "workout"]), svc._stamp())
    # fresher memory ranks first on the same topic
    _, rel = __import__("memory.retrieval", fromlist=["x"]).select(svc.store.list("u"), "gym workout plan", svc.today())
    assert [m.key for m in rel][:2] == ["gym2", "gym"]
    # using a memory keeps it alive
    svc._today = date(2026, 6, 1)
    svc.start_conversation("u", "c", "workout plan at the gym")
    svc._today = date(2026, 8, 1)
    assert svc.prune("u", max_idle_days=150) == []  # used in June: still fresh
    svc._today = date(2027, 1, 1)
    gone = svc.prune("u", max_idle_days=150)
    assert set(gone) == {"Goes to the gym on Mondays", "Swims on Fridays"}
    assert {m.key for m in svc.store.list("u")} == {"city", "units"}  # profile lasts 3x, prefs stay


def test_preview_does_not_count_as_use():
    svc = _svc_with(Memory("u", "city", "Lives in Pune", keywords=["near"]))
    svc.start_conversation("u", "c", "anything near me?", mark_used=False)
    assert svc.store.get("u", "city").use_count == 0
    svc.start_conversation("u", "c", "anything near me?")
    assert svc.store.get("u", "city").use_count == 1


def test_meaning_based_retrieval_without_shared_words():
    svc = _svc_with(Memory("u", "app", "Building a Flutter app for a startup", keywords=["flutter", "app"]),
                    Memory("u", "novel", "Writing a novel", keywords=["novel", "chapter"]))
    _, ctx = svc.start_conversation("u", "c", "how do I write a widget test?")
    assert "Flutter" in ctx and "novel" not in ctx


def test_code_flags_sensitive_text_the_model_missed():
    res = ExtractionResult(ops=[
        MemoryOp("add", "volunteer", "Volunteers at a Buddhist temple on Saturdays", category="profile"),
        MemoryOp("add", "pay", "Earns 30 LPA", category="profile"),
        MemoryOp("add", "novel", "Writing a novel; character Lucia has a peanut allergy", category="project"),
        MemoryOp("add", "diab", "Has type 2 diabetes", category="profile", explicit_consent=True),
    ])
    d = {x.op.key: x for x in policy.decide(res)}
    assert not d["volunteer"].allowed and not d["pay"].allowed
    assert d["novel"].allowed and not d["novel"].op.sensitive  # fiction
    assert d["diab"].allowed and d["diab"].op.sensitive  # consented, but flagged


def test_food_questions_include_sensitive_diet_and_allergy_facts():
    def mem(key, text):
        return Memory(user_id="u", key=key, text=text, category="health", sensitive=True)
    stored = [mem("allergies", "Shellfish allergy"), mem("diet", "Low-salt diet"),
              mem("health_back", "Has a bad back")]
    for message in ["what should I cook for dinner tonight?", "any quick lunch ideas?",
                    "recommend a restaurant", "give me a dessert recipe", "what can I eat?"]:
        _, relevant = select(stored, message, date(2026, 11, 25))
        assert {m.key for m in relevant} == {"allergies", "diet"}, message
    for message in ["help me write a cover letter", "how do I write a widget test?",
                    "plan my marathon training"]:
        assert select(stored, message, date(2026, 11, 25)) == ([], []), message
