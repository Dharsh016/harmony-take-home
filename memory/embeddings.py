"""Optional local embeddings (no API calls). Without a library, retrieval works as before.

All thresholds live here. How they were chosen, with BAAI/bge-small-en-v1.5:

- A message and a memory compared directly separate badly: "tell me a joke" scored 0.53
  against "Shellfish allergy" and "what should I order?" only 0.43. So a direct match only
  counts when very high (unrelated pairs reached 0.65), and higher still for sensitive facts.
- Whether a message is about food works better: its best similarity to FOOD_EXAMPLES minus
  its best similarity to OTHER_EXAMPLES. At 0.05 some food messages can still be missed;
  at 0.0 "what should I watch tonight?" brought up health facts, so 0.05 was kept.
- "what should I order?" was a near tie with shopping, so it is now one of FOOD_EXAMPLES
  (which means that sentence no longer tests how well the model generalises).

These are judged on a small hand-written sample, not a proper benchmark.
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from pathlib import Path

SIM_THRESHOLD = 0.68            # direct message <-> memory match
SENSITIVE_SIM_THRESHOLD = 0.75  # same, for sensitive memories
FOOD_MARGIN = 0.05              # food-example similarity minus other-example similarity

FOOD_EXAMPLES = ["what should I eat?", "what should I cook?", "suggest a meal",
                 "where should we go to eat?", "I want a snack", "give me a recipe?"]
OTHER_EXAMPLES = ["help me with my work", "fix my code", "write an email", "tell me a fact",
                  "help me plan a trip", "how do I exercise?", "help me with a device or account",
                  "help with maths", "recommend a book or a film", "what clothes should I put on?",
                  "what present should I buy?"]

FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # thresholds were NOT chosen on this one


def _unit(v) -> list[float]:
    v = [float(x) for x in v]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    """Both vectors are already unit length."""
    return sum(x * y for x, y in zip(a, b))


class Embedder:
    def __init__(self, name: str, encode):
        self.name, self._encode = name, encode
        self._food = self._other = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_unit(v) for v in self._encode(texts)]

    def is_food(self, message_vector: list[float]) -> bool:
        if self._food is None:
            self._other = self.embed(OTHER_EXAMPLES)
            self._food = self.embed(FOOD_EXAMPLES)
        best = lambda group: max(cosine(message_vector, v) for v in group)
        return best(self._food) - best(self._other) >= FOOD_MARGIN


def _load() -> Embedder:
    try:
        from fastembed import TextEmbedding
    except ImportError:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(ST_MODEL)
        return Embedder(ST_MODEL, st.encode)
    # fastembed's default cache is the temp folder, which gets cleaned; keep the model.
    model = TextEmbedding(FASTEMBED_MODEL, cache_dir=str(Path.home() / ".cache" / "fastembed"))
    return Embedder(FASTEMBED_MODEL, lambda texts: model.embed(texts))


@lru_cache(maxsize=1)
def get_embedder() -> Embedder | None:
    """Load the model once per process. None (with one line saying why) if unavailable."""
    if os.environ.get("HARMONY_EMBEDDINGS") == "off":
        return None
    try:
        e = _load()
        e.is_food(e.embed(["warm up"])[0])  # pay the start-up cost now, not on the first reply
        return e
    except Exception as err:  # not installed, or the model could not be downloaded
        print(f"[memory] embeddings unavailable ({type(err).__name__}); using keyword/concept "
              "retrieval (pip install fastembed)", file=sys.stderr)
        return None
