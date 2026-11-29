"""Lightweight stdlib HTTP + SSE server for the isolated cesso tournament & arena viewer."""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from cesso.viewer.live_match import LiveArena
from cesso.viewer.parser import (
    fetch_hetzner_live_snapshot,
    list_tournament_runs,
    load_tournament_game,
    load_tournament_run,
)

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"


class ViewerServer:
    """Serves the browser UI, tournament APIs, and isolated Live Personality Arena."""

    def __init__(
        self,
        benchmarks_dir: Path | str = Path(".cesso/benchmarks"),
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.benchmarks_dir = Path(benchmarks_dir)
        self.host = host
        self.arena = LiveArena()
        self._httpd = self._build_httpd(host, port)
        self.port = self._httpd.server_address[1]
        self._thread: threading.Thread | None = None

    def _build_httpd(self, host: str, port: int) -> ThreadingHTTPServer:
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, payload: Any, status: int = 200) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path

                if path in ("/", "/index.html"):
                    html = STATIC_HTML.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                if path == "/api/tournaments":
                    self._send_json({"runs": list_tournament_runs(server_ref.benchmarks_dir)})
                    return

                if path.startswith("/api/tournaments/"):
                    parts = [p for p in path.split("/") if p]
                    # /api/tournaments/<run_id>
                    if len(parts) == 3:
                        try:
                            data = load_tournament_run(server_ref.benchmarks_dir, parts[2])
                            self._send_json(data)
                        except FileNotFoundError as exc:
                            self._send_json({"error": str(exc)}, status=404)
                        return
                    # /api/tournaments/<run_id>/games/<match_name>/<idx>
                    if len(parts) == 6 and parts[3] == "games":
                        try:
                            g = load_tournament_game(
                                server_ref.benchmarks_dir, parts[2], parts[4], int(parts[5])
                            )
                            self._send_json(g)
                        except (FileNotFoundError, ValueError) as exc:
                            self._send_json({"error": str(exc)}, status=404)
                        return

                if path == "/api/hetzner/live":
                    qs = parse_qs(parsed.query)
                    try:
                        ttl = float(qs.get("ttl", ["4"])[0])
                    except ValueError:
                        ttl = 4.0
                    self._send_json(fetch_hetzner_live_snapshot(ttl_seconds=max(2.0, ttl)))
                    return

                if path == "/api/live/status":
                    self._send_json(server_ref.arena.snapshot())
                    return

                if path == "/api/live/stream":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while True:
                            snap = json.dumps(server_ref.arena.snapshot())
                            self.wfile.write(f"data: {snap}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.15)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return

                self._send_json({"error": "Not found"}, status=404)

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                try:
                    length = max(0, int(self.headers.get("Content-Length", "0") or "0"))
                except ValueError:
                    self._send_json({"error": "Invalid Content-Length"}, status=400)
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except json.JSONDecodeError:
                    self._send_json({"error": "Invalid JSON"}, status=400)
                    return

                if parsed.path == "/api/live/start":
                    try:
                        snap = server_ref.arena.start(
                            p1_profile=str(body.get("white_profile", "vanguard-v2")),
                            p2_profile=str(body.get("black_profile", "classic")),
                            base_seconds=float(body.get("base_seconds", 10.0)),
                            inc_seconds=float(body.get("inc_seconds", 0.1)),
                            rounds=int(body.get("rounds", 10)),
                            threads=int(body.get("threads", 1)),
                        )
                        self._send_json(snap)
                    except Exception as exc:
                        self._send_json({"error": str(exc)}, status=400)
                    return

                if parsed.path == "/api/live/stop":
                    server_ref.arena.stop()
                    self._send_json(server_ref.arena.snapshot())
                    return

                self._send_json({"error": "Not found"}, status=404)

        return ThreadingHTTPServer((host, port), Handler)

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def start_in_thread(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self.arena.stop()
        self._httpd.shutdown()
        self._httpd.server_close()
