"""Tiny JSON API (stdlib only) so any device (phone, laptop) uses the same memory.

  python api.py --db memories.db --port 8000

  GET    /                               web page: view, delete, forget, preview
  GET    /users/u1/memories              list
  DELETE /users/u1/memories/<id>         delete one
  DELETE /users/u1/memories              delete all
  POST   /users/u1/context   {"message": "..."}            -> {"context": "..."}
  POST   /users/u1/forget    {"what": "my job search"}     -> {"deleted": [...]}
  POST   /users/u1/prune     {"max_idle_days": 180}        -> {"deleted": [...]}

No auth here; in production this sits behind the app's normal user auth.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cli import make_service

svc = None
PAGE = Path(__file__).parent / "web" / "index.html"


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("content-length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("content-type", "text/html; charset=utf-8")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        m = re.fullmatch(r"/users/([\w-]+)/memories", self.path)
        if not m:
            return self._send(404, {"error": "not found"})
        self._send(200, [asdict(x) for x in svc.store.list(m.group(1))])

    def do_DELETE(self):
        m = re.fullmatch(r"/users/([\w-]+)/memories(?:/(\d+))?", self.path)
        if not m:
            return self._send(404, {"error": "not found"})
        if m.group(2):
            ok = svc.store.delete_by_id(m.group(1), int(m.group(2)))
            return self._send(200 if ok else 404, {"deleted": ok})
        self._send(200, {"deleted": svc.store.delete_all(m.group(1))})

    def do_POST(self):
        m = re.fullmatch(r"/users/([\w-]+)/(context|forget|prune)", self.path)
        if not m:
            return self._send(404, {"error": "not found"})
        user, action, body = m.group(1), m.group(2), self._body()
        if action == "context":  # preview only: doesn't count as "used" for fading
            _, ctx = svc.start_conversation(user, "api", body.get("message", ""), mark_used=False)
            return self._send(200, {"context": ctx})
        if action == "prune":
            return self._send(200, {"deleted": svc.prune(user, int(body.get("max_idle_days", 180)))})
        s, _ = svc.start_conversation(user, "api", "")
        self._send(200, {"deleted": svc.on_user_message(s, f"forget {body.get('what', '')}")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="memories.db")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    svc = make_service(a.db, use_llm=False)
    print(f"serving on http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
