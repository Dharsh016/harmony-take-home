"""Run both held-out sets. Privacy checks ("lacks") must always pass; learning checks
are reported, not enforced, for the unseen set (the rule extractor isn't expected to
generalise; that is the LLM extractor's job)."""
import json
from pathlib import Path

from scripts.eval import run

D = Path(__file__).parent.parent / "data"


def test_heldout_full_score():
    ok, total = run(False, str(D / "heldout.jsonl"), str(D / "heldout_expected.json"), verbose=False)
    assert ok == total


def test_unseen_privacy_checks_hold():
    exp = json.load(open(D / "unseen_expected.json"))
    only_lacks = dict(exp, memory=[c for c in exp["memory"] if "lacks" in c and "updated" not in c["why"]], context=[])
    tmp = D.parent / ".pytest_cache" / "unseen_lacks.json"
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_text(json.dumps(only_lacks))
    ok, total = run(False, str(D / "unseen.jsonl"), str(tmp), verbose=False)
    assert ok == total
