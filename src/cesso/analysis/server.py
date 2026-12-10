"""Local HTTP JSON analysis bridge serving Vanguard (`vanguard-v2`) with CORS for Chrome."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from cesso import __version__
from cesso.analysis.analyzer import VANGUARD_PROFILE, VanguardAnalyzer

DEFAULT_ANALYSIS_HOST = "127.0.0.1"
DEFAULT_ANALYSIS_PORT = 8766


class AnalysisServer:
    """Serves local 127.0.0.1 Vanguard Top-3 analysis endpoints for the Chrome Side Panel."""

    def __init__(
        self,
        host: str = DEFAULT_ANALYSIS_HOST,
        port: int = DEFAULT_ANALYSIS_PORT,
        hash_mb: int = 128,
        threads: int = 2,
    ) -> None:
        self.host = host
        self.analyzer = VanguardAnalyzer(hash_mb=hash_mb, threads=threads)
        self._engine_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._generation = 0
        self._active_stop: threading.Event | None = None
        self._httpd = self._build_httpd(host, port)
        self.port = self._httpd.server_address[1]
        self._thread: threading.Thread | None = None

    def _begin_request(self) -> tuple[int, threading.Event]:
        with self._cancel_lock:
            self._generation += 1
            if self._active_stop is not None:
                self._active_stop.set()
                self.analyzer.request_stop()
            stop_event = threading.Event()
            self._active_stop = stop_event
            return self._generation, stop_event

    def _is_superseded(self, generation: int) -> bool:
        with self._cancel_lock:
            return generation != self._generation

    def _run_analysis(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        fen = payload.get("fen")
        if not isinstance(fen, str) or not fen.strip():
            return HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid 'fen'"}

        try:
            movetime_ms = int(payload.get("movetime_ms", 400))
            depth = int(payload.get("depth", 0))
            multipv = int(payload.get("multipv", 3))
        except (TypeError, ValueError):
            return HTTPStatus.BAD_REQUEST, {"error": "Invalid numeric analysis parameter"}

        stage = str(payload.get("stage", "deep"))
        if stage not in {"fast", "deep"}:
            stage = "deep"

        generation, stop_event = self._begin_request()
        with self._engine_lock:
            if self._is_superseded(generation):
                return HTTPStatus.OK, {
                    "fen": fen,
                    "profile": VANGUARD_PROFILE,
                    "stage": stage,
                    "cancelled": True,
                    "lines": [],
                }
            try:
                result = self.analyzer.analyze(
                    fen=fen,
                    movetime_ms=movetime_ms,
                    depth=depth,
                    multipv=multipv,
                    stage=stage,
                    stop_event=stop_event,
                )
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        return HTTPStatus.OK, result

    def _build_httpd(self, host: str, port: int) -> ThreadingHTTPServer:
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Max-Age", "600")

            def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self._send_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/api/health":
                    self._send_json(
                        {
                            "status": "ok",
                            "engine": "vanguard",
                            "profile": VANGUARD_PROFILE,
                            "version": __version__,
                            "threads": server_ref.analyzer.threads,
                            "hash_mb": server_ref.analyzer.hash_mb,
                        }
                    )
                    return
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                if path != "/api/analyze":
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                try:
                    length = max(0, int(self.headers.get("Content-Length", "0") or "0"))
                except ValueError:
                    self._send_json({"error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"error": "Invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
                    return
                if not isinstance(body, dict):
                    self._send_json({"error": "JSON body must be an object"}, status=HTTPStatus.BAD_REQUEST)
                    return

                status, response = server_ref._run_analysis(body)
                self._send_json(response, status=status)

        return ThreadingHTTPServer((host, port), Handler)

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def start_in_thread(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        with self._cancel_lock:
            if self._active_stop is not None:
                self._active_stop.set()
            self.analyzer.request_stop()
        self._httpd.shutdown()
        self._httpd.server_close()
