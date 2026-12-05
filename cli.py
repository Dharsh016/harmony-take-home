"""Command line demo.

  python cli.py replay [--llm] [--db memories.db]   replay conversations.jsonl as live chats
  python cli.py list u1                             see what is remembered
  python cli.py delete u1 <id>                      delete one memory
  python cli.py forget u1 "what I told you about my job search"
  python cli.py context u1 "plan meals for this week"   what a new chat would get
  python cli.py chat u1                             type messages; shows memory context and forgets
  python cli.py prune u1 --days 180                 let unused memories fade (delete stale/expired)
  python cli.py --batch replay                      queue finished chats instead of extracting now
  python cli.py flush [--every 3600]                send queued chats / apply finished batches
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime

from memory.batch import GeminiBatchClient, flush
from memory.embeddings import get_embedder
from memory.extractors.llm import LLMExtractor, default_fn
from memory.extractors.rules import RuleExtractor
from memory.retrieval import is_expired
from memory.schema import Conversation, Message
from memory.service import MemoryService
from memory.store import MemoryStore


def make_service(db: str, use_llm: bool, today: date | None = None, model: str | None = None,
                 sleep: float = 0.0, batch: bool = False) -> MemoryService:
    if use_llm:
        fn = default_fn(model)
        if not fn:
            sys.exit("Set GEMINI_API_KEY or ANTHROPIC_API_KEY to use --llm")
        extractor = LLMExtractor(fn, sleep=sleep)
    else:
        extractor = RuleExtractor()
    return MemoryService(MemoryStore(db, get_embedder()), extractor, today, batch)


def replay(svc: MemoryService, path: str, verbose: bool = True) -> None:
    for line in open(path, encoding="utf-8"):
        conv = Conversation.from_dict(json.loads(line))
        svc._today = datetime.fromisoformat(conv.started_at).date()
        first = conv.messages[0].content
        t0 = time.perf_counter()
        session, ctx = svc.start_conversation(conv.user_id, conv.conversation_id, first)
        ms = (time.perf_counter() - t0) * 1000
        if verbose:
            print(f"\n=== {conv.conversation_id} ({conv.user_id}, {conv.started_at[:10]})  retrieval {ms:.1f} ms")
            print(f"USER: {first[:90]}")
            print("  context: " + (ctx.replace("\n", "\n           ") if ctx else "(none)"))
        for m in conv.messages:
            if m.role == "user":
                gone = svc.on_user_message(session, m.content)
                if gone and verbose:
                    print(f"  forgot now: {gone}")
        log = svc.end_conversation(conv, session)
        if verbose:
            for a in log.applied:
                print(f"  + {a}")
            for r in log.rejected:
                print(f"  x {r}")


def show(store: MemoryStore, user: str, today: date) -> None:
    mems = store.list(user)
    if not mems:
        print(f"{user}: nothing remembered")
    for m in mems:
        flags = [f for f, on in (("always", m.always_on), ("sensitive", m.sensitive),
                                  ("expired", is_expired(m, today))) if on]
        exp = f" until {m.expires_at}" if m.expires_at else ""
        print(f"[{m.id}] {user} {m.key}: {m.text}{exp} {' '.join(flags)}".rstrip())


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="memories.db")
    p.add_argument("--llm", action="store_true", help="use the LLM extractor")
    p.add_argument("--batch", action="store_true",
                   help="queue finished chats for the Gemini Batch API (run `flush` on a schedule)")
    p.add_argument("--model", help="LLM model id, e.g. gemini-3.1-flash-lite (default: auto)")
    p.add_argument("--sleep", type=float, default=0.0,
                   help="seconds between LLM calls (free Gemini tier: try 4.5 for ~13 calls/min)")
    p.add_argument("--today", help="pretend today is YYYY-MM-DD")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay"); r.add_argument("path", nargs="?", default="data/conversations.jsonl")
    r.add_argument("-q", action="store_true")
    sub.add_parser("list").add_argument("user", nargs="?")
    d = sub.add_parser("delete"); d.add_argument("user"); d.add_argument("id", type=int)
    sub.add_parser("delete-all").add_argument("user")
    f = sub.add_parser("forget"); f.add_argument("user"); f.add_argument("what")
    c = sub.add_parser("context"); c.add_argument("user"); c.add_argument("message")
    sub.add_parser("chat").add_argument("user")
    fl = sub.add_parser("flush", help="batch mode: apply finished jobs, send waiting chats")
    fl.add_argument("--every", type=float, help="keep running, once every N seconds (3600 = hourly)")
    sub.add_parser("models", help="list Gemini models your key can use")
    pr = sub.add_parser("prune"); pr.add_argument("user", nargs="?"); pr.add_argument("--days", type=int, default=180)
    a = p.parse_args(argv)

    today = date.fromisoformat(a.today) if a.today else None
    svc = make_service(a.db, a.llm, today, a.model, a.sleep, a.batch)
    if a.cmd == "replay":
        replay(svc, a.path, verbose=not a.q)
        ex = svc.extractor
        if getattr(ex, "fn", None) is not None:
            used = "offline rules (LLM disabled after an API error)" if ex.disabled else getattr(ex.fn, "model", "?")
            print(f"\n[extractor] {used}; rule fallbacks: {ex.fallbacks}; waited {ex.waited:.0f}s for rate limits")
        print("\n=== final memory ===")
        for u in svc.store.users():
            show(svc.store, u, svc.today())
    elif a.cmd == "list":
        for u in ([a.user] if a.user else svc.store.users()):
            show(svc.store, u, svc.today())
    elif a.cmd == "delete":
        print("deleted" if svc.store.delete_by_id(a.user, a.id) else "no such memory")
    elif a.cmd == "delete-all":
        print(f"deleted {svc.store.delete_all(a.user)} memories")
    elif a.cmd == "forget":
        s, _ = svc.start_conversation(a.user, "cli", "")
        print(svc.on_user_message(s, f"forget {a.what}") or "nothing matched")
    elif a.cmd == "context":
        t0 = time.perf_counter()
        _, ctx = svc.start_conversation(a.user, "cli", a.message, mark_used=False)
        ms = (time.perf_counter() - t0) * 1000
        print(ctx or "(no memories used)")
        print(f"[memory step: {ms:.1f} ms]")
    elif a.cmd == "models":
        import os
        from memory.extractors.llm import gemini_models
        if not os.environ.get("GEMINI_API_KEY"):
            sys.exit("Set GEMINI_API_KEY first")
        print("\n".join(gemini_models(os.environ["GEMINI_API_KEY"])))
    elif a.cmd == "prune":
        for u in ([a.user] if a.user else svc.store.users()):
            for t in svc.prune(u, a.days):
                print(f"{u}: faded out: {t}")
    elif a.cmd == "chat":
        chat(svc, a.user)
    elif a.cmd == "flush":
        import os
        if not os.environ.get("GEMINI_API_KEY"):
            sys.exit("Set GEMINI_API_KEY first")
        client = GeminiBatchClient(a.model)
        while True:
            try:
                print(flush(svc, client))
            except Exception as e:
                print(f"[memory] flush failed, chats stay queued: {e}", file=sys.stderr)
            if not a.every:
                break
            time.sleep(a.every)


def chat(svc: MemoryService, user: str) -> None:
    """Minimal chat loop. Without an LLM key it shows what the assistant would be given."""
    cid = f"live-{datetime.now():%Y%m%d%H%M%S}"
    msgs: list[Message] = []
    session = None
    print("Type messages. Empty line ends the chat and saves what was learned.")
    while True:
        try:
            text = input("you> ").strip()
        except EOFError:
            break
        if not text:
            break
        if session is None:
            t0 = time.perf_counter()
            session, ctx = svc.start_conversation(user, cid, text)
            ms = (time.perf_counter() - t0) * 1000
            print(f"[memory context, {ms:.1f} ms]\n" + (ctx or "(none)"))
        gone = svc.on_user_message(session, text)
        if gone:
            print(f"[deleted now] {gone}")
        msgs.append(Message("user", text))
    if session:
        conv = Conversation(cid, user, datetime.now().astimezone().isoformat(), msgs)
        log = svc.end_conversation(conv, session)
        print("[learned]", log.applied or "nothing", "\n[rejected]", log.rejected or "nothing")


if __name__ == "__main__":
    main()
