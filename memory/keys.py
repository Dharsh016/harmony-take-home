"""Canonical memory keys, so one fact has one slot whichever extractor wrote it.

Without this, the LLM wrote `dietary_preference` while the rules wrote `diet`, and
`bakery_hours` vs `business_hours`, so an update created a second, conflicting memory
instead of replacing the first. Every op goes through `canonicalise()` before it is stored,
and the LLM prompt lists these keys so it uses them directly.
"""
from __future__ import annotations

import re

from .schema import Memory, MemoryOp
from .text import tokens

# canonical key -> aliases seen from models / old rules
CANONICAL: dict[str, list[str]] = {
    "diet": ["dietary_preference", "diet_preference", "dietary_restriction", "dietary_restrictions",
             "diet_type", "food_preference", "dietary_choice"],
    "food_dislikes": ["dislikes", "food_dislike", "disliked_foods", "disliked_ingredients", "ingredient_dislikes"],
    "allergies": ["allergy", "food_allergy", "food_allergies"],
    "distance_unit": ["units_distance", "preferred_distance_unit", "running_units", "distance_units",
                      "running_distance_unit"],
    "units": ["measurement_units", "unit_system", "preferred_units", "measurement_system", "unit_preference"],
    "reply_language": ["language", "preferred_language", "response_language", "language_preference",
                       "reply_lang", "conversation_language"],
    "spelling": ["spelling_preference", "english_variant", "language_variant", "spelling_style"],
    "answer_length": ["preferred_explanation_length", "response_length", "preferred_length", "brevity",
                      "preferred_answer_length", "answer_length_preference", "response_style", "answer_style"],
    "explanation_level": ["explanation_style", "explanation_preference", "complexity_level",
                          "explanation_depth", "explanation_complexity"],
    "format": ["response_format_preference", "format_preference", "output_format", "response_format"],
    "style_preference": ["code_style_preference", "learning_style", "example_preference"],
    "home_city": ["location", "city", "current_city", "home_location", "residence", "current_location",
                  "lives_in", "home", "hometown"],
    "occupation": ["employment_status", "job", "profession", "work", "retired", "job_title", "career",
                   "employment", "work_status"],
    "business": ["business_bakery", "business_name", "owns_business", "business_info", "bakery", "company"],
    "business_address": ["bakery_location", "business_location", "shop_address", "store_address",
                         "shop_location", "bakery_address"],
    "business_hours": ["bakery_hours", "opening_hours", "shop_hours", "store_hours", "business_opening_hours"],
    "writing_project": ["novel_project", "novel", "book_project", "writing"],
    "job_search": ["career_goal", "job_hunt", "job_search_goal", "job_seeking"],
}
_ALIAS = {a: k for k, aliases in CANONICAL.items() for a in aliases}
_PATTERNS = [
    (re.compile(r"^dislike"), "food_dislikes"),
    (re.compile(r"^(food_)?allerg"), "allergies"),
    (re.compile(r"^(shop|store|bakery|business|opening)_?.*hours$"), "business_hours"),
    (re.compile(r"^(home|current)_(city|town|location)"), "home_city"),
]

MERGE_KEYS = {"food_dislikes", "allergies"}  # list-like slots: add to them, don't overwrite

# How-to-answer slots: used in every chat, whatever the extractor said.
ALWAYS_ON = {"diet", "food_dislikes", "distance_unit", "units", "reply_language", "spelling",
             "answer_length", "explanation_level", "format", "style_preference"}
_STYLE_TEXT = re.compile(r"\b(spelling|reply|replies|respond|answers?|explanations?|format|bullet|units?|"
                         r"metric|imperial|kilomet|miles|language|tone|concise|short|brief|examples)\b", re.I)


def canonical_key(key: str) -> str:
    if key in CANONICAL:
        return key
    if key in _ALIAS:
        return _ALIAS[key]
    for pat, target in _PATTERNS:
        if pat.search(key):
            return target
    return key


def _similar(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def canonicalise(op: MemoryOp, existing: list[Memory]) -> MemoryOp:
    """Map the op onto the slot it belongs to. Changes op in place and returns it."""
    op.key = canonical_key(op.key)
    if op.op == "delete":
        return op
    by_key = {m.key: m for m in existing}
    # Safety net for keys we don't know: a near-identical fact in the same category is the same slot.
    if op.key not in by_key:
        best = max(((_similar(op.text, m.text), m) for m in existing if m.category == op.category),
                   default=(0.0, None), key=lambda x: x[0])
        if best[1] is not None and best[0] >= 0.5:
            op.key = best[1].key
    prev = by_key.get(op.key)
    if prev and op.key in MERGE_KEYS and not tokens(prev.text) <= tokens(op.text):
        op.text = f"{prev.text}; {op.text}"  # "dislikes cilantro" + "dislikes mushrooms": keep both
        op.keywords = sorted(set(prev.keywords) | set(op.keywords))
    op.op = "update" if prev else "add"
    if not op.sensitive and (op.key in ALWAYS_ON or (op.category == "preference" and _STYLE_TEXT.search(op.text))):
        op.always_on = True
    return op
