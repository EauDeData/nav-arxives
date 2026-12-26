"""A stand-in for vLLM's OpenAI-compatible server, with scripted replies."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SLOW = "SLOW"  # a scripted reply that takes for ever


def act(tool: str, **arguments) -> str:
    return f"I look. <action>{json.dumps(dict(tool=tool, **arguments))}</action>"


class FakeModel:
    def __init__(self, replies=(), models=("navigator",), status: int = 200):
        self.replies, self.models, self.status = list(replies), models, status
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.delay = 0.0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, value) -> None:
                body = value if isinstance(value, bytes) else json.dumps(value).encode()
                self.send_response(fake.status)
                if fake.status in (301, 302, 307):
                    self.send_header("Location", "http://127.0.0.1:9/elsewhere")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                fake.headers.append(dict(self.headers))
                self._send(dict(data=[dict(id=m) for m in fake.models]))

            def do_POST(self):  # noqa: N802
                fake.headers.append(dict(self.headers))
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                turn = sum(m["role"] == "assistant" for m in body["messages"])
                fake.requests.append(body)
                time.sleep(fake.delay)
                text = fake.replies[min(turn, len(fake.replies) - 1)]
                if text == SLOW:
                    time.sleep(4)
                if isinstance(text, bytes):
                    return self._send(text)
                self._send(dict(choices=[dict(message=dict(role="assistant", content=text))]))

            def log_message(self, *args):
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, address):
                pass  # a client that hangs up is part of the tests

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
