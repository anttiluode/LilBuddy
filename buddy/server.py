"""A tiny local web server (standard library only): the page, the mind's state as JSON, and two inputs.

    GET  /          the page
    GET  /state     snapshot of the mind (polled by the page)
    POST /say       {"text": ..., "mode": "ask" | "tell"}
    POST /control   {"think": bool, "foresight": bool, "speak": bool, "dose": float, "pace": float, "rho": float}

Public mode (a shared LilBuddy, e.g. a Hugging Face Space): everyone talks to the same one; /control is closed;
a message is at most MAX_LEN characters, one per visitor every GAP seconds, and at most QUEUE wait at once.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")
MAX_LEN, GAP, QUEUE = 600, 20.0, 3


def make_handler(mind, public=False):
    last, lock = {}, threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, open(PAGE, "rb").read(), "text/html")
            elif self.path.startswith("/state"):
                st = mind.snapshot()
                st["public"] = public
                self._send(200, json.dumps(st))
            else:
                self._send(404, "{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, '{"error": "bad json"}')
            if self.path == "/say":
                text = str(data.get("text", ""))
                if public:
                    who = (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()
                    now = time.time()
                    with lock:
                        wait = GAP - (now - last.get(who, 0))
                        if wait > 0:
                            return self._send(429, json.dumps({"error": f"wait {int(wait) + 1} s before the next message"}))
                        if mind.inbox.qsize() >= QUEUE:
                            return self._send(429, '{"error": "LilBuddy has messages waiting; try again soon"}')
                        last[who] = now
                    text = text[:MAX_LEN]
                mind.submit("tell" if data.get("mode") == "tell" else "ask", text)
                return self._send(200, '{"ok": true}')
            if self.path == "/control":
                if public:
                    return self._send(403, '{"error": "controls are off on the shared LilBuddy"}')
                mind.control(**{k: v for k, v in data.items() if k in ("think", "foresight", "speak", "dose", "pace", "rho")})
                return self._send(200, '{"ok": true}')
            self._send(404, "{}")
    return H


def serve(mind, host="127.0.0.1", port=7860, public=False):
    srv = ThreadingHTTPServer((host, port), make_handler(mind, public))
    return srv
