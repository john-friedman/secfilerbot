from __future__ import annotations

import json
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..agent import FilingAgent


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
AGENT = FilingAgent()


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            self._send_file(STATIC / "index.html", "text/html; charset=utf-8")
            return
        if self.path.startswith("/src/"):
            self._send_file(STATIC / self.path.lstrip("/"), "text/javascript; charset=utf-8")
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path not in {"/api/chat", "/api/chat/stream"}:
            self.send_error(404)
            return

        started = time.time()
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        files = payload.get("files") or []
        print(
            f"{self.path} start: {len(files)} file(s), "
            f"{sum(len(str(file.get('content') or '')) for file in files)} chars"
        )
        if self.path == "/api/chat/stream":
            self._send_stream(payload, started)
            return

        result = AGENT.chat(
            message=payload.get("message", ""),
            session_id=payload.get("session_id"),
            files=payload.get("files") or [],
            updates=payload.get("updates"),
            model=payload.get("model"),
            config=request_config(payload),
        )
        self._send_json(result)
        print(f"{self.path} done: {time.time() - started:.2f}s")

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, payload: dict, started: float) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        try:
            for event in AGENT.chat_stream(
                message=payload.get("message", ""),
                session_id=payload.get("session_id"),
                files=payload.get("files") or [],
                updates=payload.get("updates"),
                model=payload.get("model"),
                config=request_config(payload),
            ):
                self.wfile.write(json.dumps(event).encode("utf-8") + b"\n")
                self.wfile.flush()
        except BrokenPipeError:
            return
        except Exception as exc:
            error = {"type": "error", "message": str(exc)}
            self.wfile.write(json.dumps(error).encode("utf-8") + b"\n")
            self.wfile.flush()
        finally:
            print(f"{self.path} done: {time.time() - started:.2f}s")


def request_config(payload: dict) -> dict:
    config = payload.get("config")
    data = dict(config) if isinstance(config, dict) else {}

    if payload.get("model") and not data.get("model"):
        data["model"] = payload.get("model")
    if payload.get("agent_response_format") and not data.get("agent_response_format"):
        data["agent_response_format"] = payload.get("agent_response_format")
    if payload.get("response_format") and not data.get("agent_response_format"):
        data["agent_response_format"] = payload.get("response_format")

    return data


def run(host: str = "127.0.0.1", port: int = 8000, model: str | None = None) -> None:
    if model:
        AGENT.model = model
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"SEC Filing Agent running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSEC Filing Agent stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run()
