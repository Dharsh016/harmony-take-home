"""Tiny JSON API (stdlib only) so any device (phone, laptop) uses the same memory.

  python api.py --db memories.db --port 8000

  GET    /users/u1/memories              list
  DELETE /users/u1/memories/<id>         delete one
  DELETE /users/u1/memories              delete all
  POST   /users/u1/context   {"message": "..."}            -> {"context": "..."}
  POST   /users/u1/forget    {"what": "my job search"}     -> {"deleted": [...]}

No auth here; in production this sits behind the app's normal user auth.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cli import make_service

svc = None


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
        m = re.fullmatch(r"/users/([\w-]+)/(context|forget)", self.path)
        if not m:
            return self._send(404, {"error": "not found"})
        user, action, body = m.group(1), m.group(2), self._body()
        if action == "context":
            _, ctx = svc.start_conversation(user, "api", body.get("message", ""))
            return self._send(200, {"context": ctx})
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
