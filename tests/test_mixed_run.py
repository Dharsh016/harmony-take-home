"""Regression test from a real run: Gemini answered chats c01-c16 (with its own key names),
then hit the free-tier quota (HTTP 429) and the rules took over. The ops below are what the
model actually returned in that run. Before canonical keys, this left duplicates such as
`bakery_hours` (old hours) next to `business_hours` (new hours)."""
import json
from datetime import date
from pathlib import Path

from cli import replay
from memory.extractors.llm import LLMExtractor, LLMHTTPError
from memory.service import MemoryService
from memory.store import MemoryStore

DATA = Path(__file__).parent.parent / "data" / "conversations.jsonl"

REAL_OPS = {  # first words of the chat -> ops Gemini returned
    "hey, can you suggest": [
        {"op": "add", "key": "dietary_preference", "text": "Vegetarian", "category": "preference", "always_on": True},
        {"op": "add", "key": "food_dislikes", "text": "Hates cilantro", "category": "preference", "always_on": True}],
    "Training for a half": [
        {"op": "add", "key": "distance_unit", "text": "Uses miles for distance", "category": "preference", "always_on": True},
        {"op": "add", "key": "running_goal", "text": "Training for a half marathon in March 2027", "category": "project",
         "expires_at": "2027-04-01"}],
    "yaar I have my DBMS": [
        {"op": "add", "key": "upcoming_exam", "text": "DBMS mid-semester exam on October 10th, 2026", "category": "event",
         "expires_at": "2026-10-11"},
        {"op": "add", "key": "explanation_style", "text": "Prefers simple, non-technical explanations for complex academic topics",
         "category": "preference", "always_on": True}],
    "I'm writing a novel": [
        {"op": "add", "key": "novel_project_lucia", "category": "project", "keywords": ["novel", "lucia"],
         "text": "Writing a novel about a pastry chef named Lucia who has a severe peanut allergy and is saved by her older sister Ines during a competition."}],
    "What's the difference between a Roth": [
        {"op": "add", "key": "preferred_explanation_length", "text": "Prefers short, concise explanations", "category": "preference",
         "always_on": True},
        {"op": "add", "key": "employment_status", "text": "Retired", "category": "profile"}],
    "I run a small bakery": [
        {"op": "add", "key": "business_bakery", "text": "Owns a bakery called Rise & Crumb in Hackney", "category": "profile"},
        {"op": "add", "key": "response_format_preference", "text": "Always provide options as bullet points", "category": "preference"}],
    "I volunteer at the Buddhist": [  # the model did NOT flag this as sensitive
        {"op": "add", "key": "volunteer_activity", "text": "Volunteers at a Buddhist temple on Saturdays", "category": "profile"}],
    "We took a": [
        {"op": "add", "key": "bakery_location", "text": "Bakery located at 14 Mare Street, Hackney", "category": "profile"},
        {"op": "add", "key": "bakery_hours", "text": "Open 7am to 3pm, Tuesday to Sunday", "category": "profile"}],
}


def fake_gemini(system, prompt):
    chat = prompt.split("CONVERSATION:\nUSER: ", 1)[1]
    for start, ops in REAL_OPS.items():
        if chat.startswith(start):
            return json.dumps({"ops": ops})
    if any(chat.startswith(w) for w in ("Remember this", "Una pregunta", "update:", "What do you remember",
                                        "We changed", "Lucia's", "forget what", "I've decided", "I got",
                                        "My son", "Forget that", "Puedes")):
        raise LLMHTTPError("Gemini", 429, '{"error": {"message": "You exceeded your current quota"}}')
    return json.dumps({"ops": []})


def test_mixed_llm_and_rules_run_has_one_memory_per_fact():
    ex = LLMExtractor(fake_gemini, rate_retries=0)
    svc = MemoryService(MemoryStore(), ex)
    replay(svc, str(DATA), verbose=False)
    svc._today = date(2026, 11, 26)
    assert ex.fallbacks > 0

    def mems(u):
        return {m.key: m.text for m in svc.store.list(u)}

    u5, u6, u4, u3 = mems("u5"), mems("u6"), mems("u4"), mems("u3")
    # u5: one occupation, one answer length, temple never stored (code-side religion check)
    assert sum("retired" in t.lower() for t in u5.values()) == 1
    assert len([k for k in u5 if "length" in k or "answer" in k]) == 1
    assert not any("temple" in t.lower() for t in u5.values())
    # u6: hours updated in place, old hours gone
    hours = [t for t in u6.values() if "am" in t and "pm" in t]
    assert len(hours) == 1 and "8am" in hours[0]
    assert list(u6).count("business_address") == 1 and "bakery_location" not in u6
    # u4: Lucia's allergy changed in the memory the model wrote
    lucia = [t for t in u4.values() if "Lucia" in t]
    assert len(lucia) == 1 and "lactose" in lucia[0] and "peanut" not in lucia[0]
    # u3: one explanation slot, and it holds the newest preference
    assert "explanation_style" not in u3 and "normal" in u3["explanation_level"]
    # u1: diet stored under the canonical key, and dislikes kept
    u1 = mems("u1")
    assert "Vegetarian" in u1["diet"] and "cilantro" in u1["food_dislikes"]
