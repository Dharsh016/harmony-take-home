"""Score the memory layer on a set of chats it was NOT tuned on.

  python scripts/eval.py                 # offline rule extractor
  python scripts/eval.py --llm           # LLM extractor (needs GEMINI_API_KEY or ANTHROPIC_API_KEY)

Checks two things: what ends up stored (has / lacks) and what a new chat is given (context).
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cli import make_service, replay  # noqa: E402


def run(use_llm: bool, data: str, expected: str, verbose: bool = True, model: str | None = None,
        sleep: float = 0.0, show_chats: bool = False) -> tuple[int, int]:
    exp = json.load(open(expected, encoding="utf-8"))
    svc = make_service(":memory:", use_llm, model=model, sleep=sleep)
    replay(svc, data, verbose=show_chats)
    svc._today = date.fromisoformat(exp["today"])
    ok = total = 0
    for c in exp["memory"]:
        blob = " | ".join(m.text for m in svc.store.list(c["user"])).lower()
        want = c.get("has") or c.get("lacks")
        passed = (want.lower() in blob) if "has" in c else (want.lower() not in blob)
        ok += passed; total += 1
        if verbose:
            print(f"{'PASS' if passed else 'FAIL'}  memory  {c['user']} {'has' if 'has' in c else 'lacks'} "
                  f"{want!r:20} ({c['why']})")
    for c in exp["context"]:
        _, ctx = svc.start_conversation(c["user"], "eval", c["message"])
        low = ctx.lower()
        passed = all(h.lower() in low for h in c.get("has", [])) and not any(x.lower() in low for x in c.get("lacks", []))
        ok += passed; total += 1
        if verbose:
            print(f"{'PASS' if passed else 'FAIL'}  context {c['user']} {c['message']!r}")
    if verbose:
        print(f"\nscore: {ok}/{total}")
    return ok, total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--llm", action="store_true")
    p.add_argument("--model")
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between LLM calls")
    p.add_argument("-v", action="store_true", help="also show what each chat stored/rejected")
    p.add_argument("--data", default=str(ROOT / "data/heldout.jsonl"))
    p.add_argument("--expected", default=str(ROOT / "data/heldout_expected.json"))
    a = p.parse_args()
    run(a.llm, a.data, a.expected, model=a.model, sleep=a.sleep, show_chats=a.v)
