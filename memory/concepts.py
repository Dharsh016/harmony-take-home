"""Meaning-based matching without a model: a small hand-built concept map.

Words are mapped to broad topics, so "what should I cook tonight?" matches a memory about
diabetes and food even though they share no word, and "widget test" matches a Flutter app.
It is offline, deterministic and takes microseconds. An embedding model would cover more
paraphrases; `retrieval.py` is written so one can be dropped in later.
"""
from __future__ import annotations

from .text import stem

CONCEPTS: dict[str, list[str]] = {
    "food": ["food", "eat", "eating", "cook", "cooking", "dinner", "lunch", "breakfast", "meal", "recipe",
             "snack", "protein", "traybake", "bake", "kitchen", "diet", "vegetarian", "vegan", "pescatarian",
             "restaurant", "menu", "grocery", "groceries", "dessert", "cilantro", "chicken", "fish", "shellfish"],
    "place": ["near", "nearby", "local", "around", "city", "area", "neighbourhood", "neighborhood", "cafe",
              "restaurant", "bookshop", "shop", "coworking", "gym", "park", "weather", "commute", "live",
              "home", "moved", "relocated", "recommend"],
    "fitness": ["run", "running", "jog", "marathon", "race", "training", "workout", "gym", "exercise", "pace",
                "stretch", "knee", "protein", "fitness", "sport", "swim", "cycle"],
    "units": ["km", "kilometre", "kilometer", "mile", "miles", "kg", "kilogram", "gram", "grams", "pound",
              "lbs", "metric", "imperial", "unit", "units", "celsius", "fahrenheit", "distance", "weight",
              "si", "measure"],
    "writing": ["write", "writing", "letter", "cover", "email", "proofread", "essay", "caption", "spelling",
                "draft", "paragraph", "edit", "speech", "post", "message", "note", "grammar"],
    "software": ["app", "code", "coding", "flutter", "widget", "test", "bug", "api", "function", "python",
                 "state", "deploy", "frontend", "backend", "debug", "dart", "react", "database", "sql"],
    "study": ["exam", "study", "revision", "revise", "semester", "sem", "timetable", "college", "quiz",
              "lecture", "assignment", "homework", "dbms", "class", "course"],
    "career": ["job", "career", "interview", "resume", "cv", "portfolio", "salary", "offer", "colleague",
               "manager", "promotion", "role", "hiring", "work"],
    "family": ["wedding", "birthday", "gift", "anniversary", "sister", "brother", "wife", "husband",
               "partner", "mother", "father", "mom", "dad", "family", "sangeet", "party"],
    "health": ["sugar", "glucose", "diabetes", "allergy", "allergic", "symptom", "doctor", "medication",
               "medicine", "pain", "sore", "health", "sleep", "blood"],
    "travel": ["pack", "packing", "trip", "flight", "hotel", "travel", "holiday", "vacation", "visit"],
    "business": ["shop", "bakery", "customer", "sign", "hours", "sales", "caption", "instagram", "menu",
                 "opening", "store", "business", "staff", "rota"],
    "fiction": ["novel", "chapter", "scene", "character", "story", "editor", "plot", "manuscript", "book"],
    "language": ["spanish", "english", "hindi", "french", "language", "translate", "spelling", "british",
                 "american", "reply", "respond"],
}

_INDEX: dict[str, set[str]] = {}
for _concept, _words in CONCEPTS.items():
    for _w in _words:
        _INDEX.setdefault(stem(_w), set()).add(_concept)


def concepts(toks: set[str]) -> set[str]:
    out: set[str] = set()
    for t in toks:
        out |= _INDEX.get(t, set())
    return out
