"""Guard against conflicting concurrent Lichess bot sessions on the same token."""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from typing import Any

from cesso.cloud.hetzner import HetznerClient


class DuplicateBotSessionError(RuntimeError):
    """Raised when an existing bot session or active game is detected."""


def probe_local_lichess_processes() -> list[str]:
    """Return any running local lichess-bot processes."""
    proc = subprocess.run(["pgrep", "-fl", "lichess-bot"], text=True, capture_output=True)
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def probe_local_docker_containers() -> list[str]:
    """Return running local Docker containers related to cesso or lichess-bot."""
    proc = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}} ({{.Status}})"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        return []
    return [
        line.strip()
        for line in proc.stdout.splitlines()
        if "cesso" in line.lower() or "lichess" in line.lower()
    ]


def probe_hetzner_lichess_vms() -> list[dict[str, Any]]:
    """Return any running Hetzner servers tagged managed-by=cesso,role=lichess."""
    try:
        return HetznerClient().list_managed_servers(role="lichess")
    except Exception:
        return []


def probe_lichess_active_games(token: str) -> list[str]:
    """Check Lichess API /api/account/playing for currently active games on this token."""
    req = urllib.request.Request(
        "https://lichess.org/api/account/playing",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [g.get("gameId", "unknown") for g in payload.get("nowPlaying", [])]
    except urllib.error.URLError:
        return []


def check_no_duplicate_session(
    *,
    local_processes: list[str] | None = None,
    docker_containers: list[str] | None = None,
    hetzner_servers: list[dict[str, Any]] | None = None,
    active_lichess_games: list[str] | None = None,
    token: str | None = None,
) -> None:
    """Abort if another local process, Docker container, Hetzner VM, or active game is running."""
    procs = probe_local_lichess_processes() if local_processes is None else local_processes
    if procs:
        raise DuplicateBotSessionError(
            f"Refusing to launch: active local lichess-bot process detected: {procs}"
        )

    containers = probe_local_docker_containers() if docker_containers is None else docker_containers
    if containers:
        raise DuplicateBotSessionError(
            f"Refusing to launch: active local Docker container detected: {containers}"
        )

    vms = probe_hetzner_lichess_vms() if hetzner_servers is None else hetzner_servers
    if vms:
        names = [v.get("name", "unknown") for v in vms]
        raise DuplicateBotSessionError(
            f"Refusing to launch: active Hetzner Lichess VM(s) detected: {names}"
        )

    games = (
        (probe_lichess_active_games(token) if token else [])
        if active_lichess_games is None
        else active_lichess_games
    )
    if games:
        raise DuplicateBotSessionError(
            f"Refusing to launch: active Lichess game(s) already in progress: {games}"
        )
