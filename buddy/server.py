"""A tiny local web server (standard library only): the page, the mind's state as JSON, and two inputs.

    GET  /          the page
    GET  /state     snapshot of the mind (polled by the page)
    POST /say       {"text": ..., "mode": "ask" | "tell"}
    POST /control   {"think": bool, "foresight": bool, "speak": bool, "dose": float, "pace": float, "rho": float}
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")


def make_handler(mind):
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
                self._send(200, json.dumps(mind.snapshot()))
            else:
                self._send(404, "{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, '{"error": "bad json"}')
            if self.path == "/say":
                mind.submit("tell" if data.get("mode") == "tell" else "ask", data.get("text", ""))
                return self._send(200, '{"ok": true}')
            if self.path == "/control":
                mind.control(**{k: v for k, v in data.items() if k in ("think", "foresight", "speak", "dose", "pace", "rho")})
                return self._send(200, '{"ok": true}')
            self._send(404, "{}")
    return H


def serve(mind, host="127.0.0.1", port=7860):
    srv = ThreadingHTTPServer((host, port), make_handler(mind))
    return srv
