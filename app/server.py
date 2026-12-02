"""Minimal HTTP server (Python standard library only).

  python app/server.py            -> http://localhost:8000
  POST /score   one claim as JSON  -> score, recommendation, reasons
  GET  /example?claim_id=WC711348 -> a claim from the unlabelled set (for the screen)
  GET  /health
"""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from kestrel.service import Service, ValidationError  # noqa: E402

SERVICE = Service()
INDEX = (ROOT / "app" / "index.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, indent=2).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, INDEX, "text/html; charset=utf-8")
        if u.path == "/health":
            return self._send(200 if SERVICE.ready else 503,
                              {"ready": SERVICE.ready, "problem": SERVICE.problem})
        if u.path == "/example":
            cid = parse_qs(u.query).get("claim_id", [None])[0]
            res = SERVICE.example(cid)
            return self._send(404 if "error" in res else 200, res)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/score":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 20_000:
                return self._send(413, {"error": "one claim at a time, please"})
            rec = json.loads(self.rfile.read(n) or b"{}")
            res = SERVICE.score(rec)
            if "error" in res:
                return self._send(res.get("status", 503), res)
            return self._send(200, res)
        except json.JSONDecodeError:
            return self._send(400, {"error": "Body must be JSON."})
        except ValidationError as e:
            return self._send(422, {"error": str(e)})
        except Exception as e:  # keep the server up; say what went wrong
            return self._send(500, {"error": f"Could not score this claim: {type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    if not SERVICE.ready:
        print("WARNING:", SERVICE.problem, file=sys.stderr)
    print(f"Kestrel claim review running on http://localhost:{port}", file=sys.stderr)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
