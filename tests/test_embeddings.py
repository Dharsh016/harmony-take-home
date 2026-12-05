"""Embedding retrieval with a fake deterministic embedder: checks the wiring, not the model."""
import sqlite3
import sys
import time
from datetime import date

import pytest

from memory import embeddings
from memory.retrieval import select
from memory.schema import Memory
from memory.service import MemoryService
from memory.store import SCHEMA, MemoryStore

TODAY = date(2026, 11, 25)
FOOD_WORDS = ("eat", "cook", "meal", "snack", "recipe", "order", "dinner", "hungry")


def fake_embedder():
    def encode(texts):  # axes: food, code, other question, other fact
        out = []
        for t in texts:
            words = t.lower()
            if any(w in words.split() or w + "?" in words.split() for w in FOOD_WORDS):
                out.append([1, 0, 0, 0])
            else:
                if "code" in words or "widget" in words:
                    out.append([0, 1, 0, 0])
                else:
                    asks = words.endswith("?") or words.startswith("help")
                    out.append([0, 0, 1, 0] if asks else [0, 0, 0, 1])
        return out
    return embeddings.Embedder("fake", encode)


def mem(key, text, sensitive=True):
    return Memory(user_id="u", key=key, text=text, category="health", sensitive=sensitive)


def service(*memories):
    svc = MemoryService(MemoryStore(embedder=fake_embedder()), None, today=TODAY)
    for m in memories:
        svc.store.upsert(m)
    return svc


def shown(svc, message):
    return set(svc.start_conversation("u", "c", message, mark_used=False)[0].shown)


@pytest.mark.parametrize("message", ["what should I order?", "dinner ideas", "I'm hungry"])
def test_food_paraphrases_find_diet_and_allergy(message):
    svc = service(mem("diet", "Low-salt diet"), mem("allergies", "Shellfish allergy"))
    assert shown(svc, message) == {"diet", "allergies"}


@pytest.mark.parametrize("message", ["help me write a cover letter", "how do I write a widget test?",
                                     "what is the capital of France?"])
def test_unrelated_questions_find_nothing(message):
    svc = service(mem("diet", "Low-salt diet"), mem("allergies", "Shellfish allergy"),
                  mem("health_diabetes", "Has type 2 diabetes"))
    assert shown(svc, message) == set()


def test_pollen_allergy_stays_out_of_food_questions():
    for message in ["what should I order?", "dinner ideas", "I'm hungry", "what should I cook?"]:
        assert shown(service(mem("allergies", "Pollen allergy")), message) == set()
    both = service(mem("allergies", "Pollen allergy; Shellfish allergy"))
    assert shown(both, "dinner ideas") == {"allergies"}


def test_diabetes_appears_before_a_run():
    svc = service(mem("health_diabetes", "Has type 2 diabetes"))
    assert shown(svc, "what should I eat before my run?") == {"health_diabetes"}


def test_sensitive_needs_a_higher_similarity():
    between = (embeddings.SIM_THRESHOLD + embeddings.SENSITIVE_SIM_THRESHOLD) / 2
    vectors = {"x": [between, (1 - between ** 2) ** 0.5, 0]}
    e = embeddings.Embedder("fake", lambda texts: [[1, 0, 0] if t == "zzz" else [0, 0, 1] for t in texts])
    for sensitive, expected in ((False, 1), (True, 0)):
        _, rel = select([mem("x", "Something", sensitive)], "zzz", TODAY, e, vectors)
        assert len(rel) == expected


def test_old_database_is_migrated_and_filled(tmp_path):
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)  # the schema without embedding columns
    db.execute("INSERT INTO memories(user_id,key,text,category,created_at,updated_at) "
               "VALUES ('u','diet','Vegan','preference','2026-11-01','2026-11-01')")
    db.commit()
    db.close()
    store = MemoryStore(path, fake_embedder())
    assert [m.text for m in store.list("u")] == ["Vegan"]
    assert set(store.vectors("u")) == {"diet"}


def test_update_replaces_the_vector_and_delete_removes_it():
    store = service(mem("note", "likes code")).store
    assert store.vectors("u")["note"] == [0, 1, 0, 0]
    store.upsert(mem("note", "likes dinner"))
    assert store.vectors("u")["note"] == [1, 0, 0, 0]
    store.delete("u", "note")
    assert store.vectors("u") == {}


def test_falls_back_without_the_libraries(monkeypatch, capsys):
    monkeypatch.delenv("HARMONY_EMBEDDINGS", raising=False)
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes the import fail
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    embeddings.get_embedder.cache_clear()
    try:
        assert embeddings.get_embedder() is None
        assert embeddings.get_embedder() is None
        assert capsys.readouterr().err.count("embeddings unavailable") == 1
    finally:
        embeddings.get_embedder.cache_clear()
    svc = MemoryService(MemoryStore(), None, today=TODAY)
    svc.store.upsert(mem("allergies", "Shellfish allergy"))
    assert shown(svc, "what should I cook?") == {"allergies"}


def test_memory_step_is_under_300ms():
    svc = service(*[mem(f"k{i}", f"fact number {i}", False) for i in range(500)])
    start = time.perf_counter()
    shown(svc, "dinner ideas")
    assert time.perf_counter() - start < 0.3
