"""Lifecycle control for launching, inspecting, tuning, and stopping cesso on Lichess."""

from __future__ import annotations

import json
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cesso.cloud.hetzner import (
    HetznerClient,
    ServerSpec,
    rsync_push,
    ssh_run,
    wait_for_ssh,
)
from cesso.cloud.ledger import BudgetLedger
from cesso.data_tools import download_books
from cesso.lichess.config import resolve_lichess_token
from cesso.lichess.guard import (
    check_no_duplicate_session,
    probe_hetzner_lichess_vms,
    probe_local_docker_containers,
    probe_local_lichess_processes,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_CONTAINER_NAME = "cesso-lichess-bot"
LOCAL_IMAGE_NAME = "cesso-lichess:latest"


def _build_env_dict(
    *,
    token: str,
    profile: str,
    threads: int,
    hash_mb: int,
    move_overhead_ms: int,
    ponder: bool,
    concurrency: int,
    matchmaking: bool,
    challenge_mode: str,
    min_rating: int,
    max_rating: int,
    rating_diff: int | None,
    token_env_var: str = "LICHESS_BOT_TOKEN",
    engine_name: str = "cesso-uci",
    template_name: str = "lichess-bot.yml.template",
    include_eval_profile: bool = True,
    risk_env_var: str | None = None,
) -> dict[str, str]:
    env = {
        token_env_var: token,
        "CESSO_TOKEN_ENV_VAR": token_env_var,
        "CESSO_ENGINE_NAME": engine_name,
        "CESSO_TEMPLATE_PATH": f"/opt/cesso/config/{template_name}",
        "CESSO_INCLUDE_EVAL_PROFILE": "true" if include_eval_profile else "false",
        "CESSO_PROFILE": profile,
        "CESSO_THREADS": str(threads),
        "CESSO_HASH": str(hash_mb),
        "CESSO_MOVE_OVERHEAD": str(move_overhead_ms),
        "CESSO_PONDER": "true" if ponder else "false",
        "CESSO_CONCURRENCY": str(concurrency),
        "CESSO_MATCHMAKING": "true" if matchmaking else "false",
        "CESSO_MATCHMAKING_MODE": challenge_mode,
        "CESSO_MIN_RATING": str(min_rating),
        "CESSO_MAX_RATING": str(max_rating),
        "CESSO_RATING_DIFF": "none" if rating_diff is None else str(rating_diff),
    }
    if risk_env_var:
        env[risk_env_var] = profile
    return env


def lichess_up(
    *,
    target: str = "local",
    repo_root: Path = REPO_ROOT,
    profile: str = "default",
    threads: int = 1,
    hash_mb: int = 128,
    move_overhead_ms: int = 100,
    ponder: bool = True,
    concurrency: int = 1,
    matchmaking: bool = False,
    challenge_mode: str = "rated",
    min_rating: int = 2200,
    max_rating: int = 2600,
    rating_diff: int | None = None,
    download_missing_books: bool = True,
    preferred_type: str | None = None,
    preferred_location: str | None = None,
    token_env_var: str = "LICHESS_BOT_TOKEN",
    container_name: str = LOCAL_CONTAINER_NAME,
    image_name: str = LOCAL_IMAGE_NAME,
    dockerfile: str = "Dockerfile",
    hetzner_role: str = "lichess",
    engine_name: str = "cesso-uci",
    template_name: str = "lichess-bot.yml.template",
    include_eval_profile: bool = True,
    risk_env_var: str | None = None,
    runtime_env_name: str = "lichess.runtime.env",
    state_file_name: str = "lichess_hetzner_state.json",
) -> dict[str, Any]:
    """Launch cesso/catfish + lichess-bot either locally (Docker) or on an on-demand Hetzner VM."""
    token = resolve_lichess_token(repo_root / ".env", env_var=token_env_var)
    check_no_duplicate_session(token=token, container_name=container_name, hetzner_role=hetzner_role)

    books_dir = repo_root / "data" / "openings"
    if download_missing_books and not list(books_dir.glob("*.bin")):
        download_books(books_dir)

    env_map = _build_env_dict(
        token=token,
        profile=profile,
        threads=threads,
        hash_mb=hash_mb,
        move_overhead_ms=move_overhead_ms,
        ponder=ponder,
        concurrency=concurrency,
        matchmaking=matchmaking,
        challenge_mode=challenge_mode,
        min_rating=min_rating,
        max_rating=max_rating,
        rating_diff=rating_diff,
        token_env_var=token_env_var,
        engine_name=engine_name,
        template_name=template_name,
        include_eval_profile=include_eval_profile,
        risk_env_var=risk_env_var,
    )

    if target == "local":
        subprocess.run(["docker", "build", "-f", dockerfile, "-t", image_name, str(repo_root)], check=True)
        runtime_env = repo_root / ".cesso" / runtime_env_name
        runtime_env.parent.mkdir(parents=True, exist_ok=True)
        runtime_env.write_text("\n".join(f"{k}={v}" for k, v in env_map.items()) + "\n", encoding="utf-8")
        runtime_env.chmod(0o600)

        books_dir.mkdir(parents=True, exist_ok=True)
        tb_dir = repo_root / "data" / "tablebases"
        tb_dir.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                container_name,
                "--restart",
                "unless-stopped",
                "--env-file",
                str(runtime_env),
                "-v",
                f"{books_dir}:/opt/cesso/data/openings:ro",
                "-v",
                f"{tb_dir}:/opt/cesso/data/tablebases:ro",
                image_name,
            ],
            check=True,
        )
        return {"target": "local", "container": container_name, "matchmaking": matchmaking, "profile": profile}

    if target == "hetzner":
        client = HetznerClient()
        candidates = client.build_candidates(
            "lichess",
            preferred_type=preferred_type,
            preferred_location=preferred_location,
        )
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        spec = ServerSpec(
            name=f"{hetzner_role}-{run_id}",
            role=hetzner_role,
            candidates=[(t, loc) for t, loc, _, _ in candidates],
            labels={"run-id": run_id},
        )
        srv = client.create_server(spec)
        try:
            wait_for_ssh(srv.ip, timeout=240)
            ssh_run(
                srv.ip,
                "mkdir -p /root/cesso /root/cesso/data/openings /root/cesso/data/tablebases && "
                "export DEBIAN_FRONTEND=noninteractive && "
                "apt-get update -qq && apt-get install -y -qq docker.io rsync ca-certificates",
            )
            rsync_push(
                srv.ip,
                repo_root,
                "/root/cesso",
                excludes=[
                    ".git",
                    ".venv",
                    ".worktrees",
                    ".cesso",
                    ".env",
                    ".env.*",
                    "__pycache__",
                    "*.pyc",
                    "*.c",
                    "*.so",
                    "build",
                    "training",
                ],
            )
            env_text = "\n".join(f"{k}={v}" for k, v in env_map.items()) + "\n"
            remote_env = f"/root/cesso/.{runtime_env_name}"
            ssh_run(
                srv.ip,
                f"umask 077 && cat > {remote_env} && chmod 600 {remote_env}",
                stdin_data=env_text,
            )
            ssh_run(
                srv.ip,
                f"cd /root/cesso && "
                f"docker build -f {shlex.quote(dockerfile)} -t {shlex.quote(image_name)} . && "
                f"docker rm -f {shlex.quote(container_name)} >/dev/null 2>&1 || true && "
                f"docker run -d --name {shlex.quote(container_name)} --restart unless-stopped "
                f"--env-file {remote_env} "
                "-v /root/cesso/data/openings:/opt/cesso/data/openings:ro "
                "-v /root/cesso/data/tablebases:/opt/cesso/data/tablebases:ro "
                f"{shlex.quote(image_name)}",
            )
        except Exception:
            client.delete_server(srv.name)
            raise

        state_file = repo_root / ".cesso" / state_file_name
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps(
                {
                    "name": srv.name,
                    "ip": srv.ip,
                    "server_type": srv.server_type,
                    "location": srv.location,
                    "hourly_eur": srv.hourly_eur,
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "target": "hetzner",
            "server": srv.name,
            "ip": srv.ip,
            "server_type": srv.server_type,
            "location": srv.location,
            "matchmaking": matchmaking,
            "profile": profile,
        }

    raise ValueError(f"Unknown target '{target}' (expected 'local' or 'hetzner')")


def lichess_status(
    target: str = "all",
    *,
    container_name: str | None = None,
    hetzner_role: str = "lichess",
) -> dict[str, Any]:
    """Report running local containers/processes and Hetzner Lichess VMs."""
    out: dict[str, Any] = {}
    if target in ("all", "local"):
        out["local_processes"] = probe_local_lichess_processes()
        out["local_containers"] = probe_local_docker_containers(container_name)
    if target in ("all", "hetzner"):
        vms = probe_hetzner_lichess_vms(role=hetzner_role)
        out["hetzner_vms"] = [
            {
                "name": v.get("name"),
                "status": v.get("status"),
                "ip": (v.get("public_net") or {}).get("ipv4", {}).get("ip"),
                "type": (v.get("server_type") or {}).get("name"),
            }
            for v in vms
        ]
    return out


def lichess_logs(
    target: str = "local",
    tail: int = 80,
    *,
    container_name: str = LOCAL_CONTAINER_NAME,
    hetzner_role: str = "lichess",
) -> str:
    """Fetch recent container logs from local Docker or Hetzner VM."""
    if target == "local":
        proc = subprocess.run(
            ["docker", "logs", "--tail", str(tail), container_name],
            text=True,
            capture_output=True,
        )
        return proc.stdout + proc.stderr
    if target == "hetzner":
        vms = probe_hetzner_lichess_vms(role=hetzner_role)
        if not vms:
            raise RuntimeError("No running Hetzner Lichess VM found.")
        ip = vms[0]["public_net"]["ipv4"]["ip"]
        proc = ssh_run(ip, f"docker logs --tail {int(tail)} {shlex.quote(container_name)} 2>&1")
        return proc.stdout
    raise ValueError(f"Unknown target '{target}'")


def lichess_matchmaking(
    *,
    enable: bool,
    target: str = "local",
    repo_root: Path = REPO_ROOT,
    challenge_mode: str | None = None,
    min_rating: int = 2200,
    max_rating: int = 2600,
    rating_diff: int | None = None,
    container_name: str = LOCAL_CONTAINER_NAME,
    image_name: str = LOCAL_IMAGE_NAME,
    hetzner_role: str = "lichess",
    runtime_env_name: str = "lichess.runtime.env",
) -> dict[str, Any]:
    """Toggle automated outgoing bot matchmaking and restart the running bot container."""
    val = "true" if enable else "false"
    rating_diff_str = "none" if rating_diff is None else str(rating_diff)
    if target == "local":
        env_path = repo_root / ".cesso" / runtime_env_name
        if not env_path.exists():
            raise RuntimeError(f"Missing {env_path}; launch with 'lichess up --target local' first.")
        lines = env_path.read_text(encoding="utf-8").splitlines()
        updates = {
            "CESSO_MATCHMAKING": val,
            "CESSO_MIN_RATING": str(min_rating),
            "CESSO_MAX_RATING": str(max_rating),
            "CESSO_RATING_DIFF": rating_diff_str,
        }
        if challenge_mode is not None:
            updates["CESSO_MATCHMAKING_MODE"] = challenge_mode
        new_lines = []
        seen = set()
        for ln in lines:
            if "=" in ln:
                k, _ = ln.split("=", 1)
                if k in updates:
                    new_lines.append(f"{k}={updates[k]}")
                    seen.add(k)
                    continue
            new_lines.append(ln)
        for k, v in updates.items():
            if k not in seen:
                new_lines.append(f"{k}={v}")
        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        env_path.chmod(0o600)
        subprocess.run(["docker", "rm", "-f", container_name], check=False, capture_output=True)
        books_dir = repo_root / "data" / "openings"
        tb_dir = repo_root / "data" / "tablebases"
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                container_name,
                "--restart",
                "unless-stopped",
                "--env-file",
                str(env_path),
                "-v",
                f"{books_dir}:/opt/cesso/data/openings:ro",
                "-v",
                f"{tb_dir}:/opt/cesso/data/tablebases:ro",
                image_name,
            ],
            check=True,
        )
        return {"target": "local", "matchmaking": enable}

    if target == "hetzner":
        vms = probe_hetzner_lichess_vms(role=hetzner_role)
        if not vms:
            raise RuntimeError("No running Hetzner Lichess VM found.")
        ip = vms[0]["public_net"]["ipv4"]["ip"]
        mode_arg = challenge_mode if challenge_mode is not None else ""
        remote_env = f"/root/cesso/.{runtime_env_name}"
        cmd = (
            f"python3 -c {shlex.quote(_REMOTE_TOGGLE_PY)} "
            f"{val} {int(min_rating)} {int(max_rating)} {shlex.quote(rating_diff_str)} {shlex.quote(mode_arg)} {shlex.quote(remote_env)} && "
            f"docker rm -f {shlex.quote(container_name)} >/dev/null 2>&1 || true && "
            f"docker run -d --name {shlex.quote(container_name)} --restart unless-stopped "
            f"--env-file {remote_env} "
            "-v /root/cesso/data/openings:/opt/cesso/data/openings:ro "
            "-v /root/cesso/data/tablebases:/opt/cesso/data/tablebases:ro "
            f"{shlex.quote(image_name)}"
        )
        ssh_run(ip, cmd)
        return {"target": "hetzner", "server": vms[0]["name"], "matchmaking": enable}

    raise ValueError(f"Unknown target '{target}'")


_REMOTE_TOGGLE_PY = """
import sys
from pathlib import Path
p = Path(sys.argv[6] if len(sys.argv) > 6 else '/root/cesso/.lichess.runtime.env')
updates = {
    'CESSO_MATCHMAKING': sys.argv[1],
    'CESSO_MIN_RATING': sys.argv[2],
    'CESSO_MAX_RATING': sys.argv[3],
    'CESSO_RATING_DIFF': sys.argv[4],
}
if len(sys.argv) > 5 and sys.argv[5]:
    updates['CESSO_MATCHMAKING_MODE'] = sys.argv[5]
lines = p.read_text().splitlines()
out = []
seen = set()
for ln in lines:
    if '=' in ln:
        k = ln.split('=', 1)[0]
        if k in updates:
            out.append(f'{k}={updates[k]}')
            seen.add(k)
            continue
    out.append(ln)
for k, v in updates.items():
    if k not in seen:
        out.append(f'{k}={v}')
p.write_text('\\n'.join(out) + '\\n')
p.chmod(0o600)
"""


def lichess_down(
    *,
    target: str = "all",
    repo_root: Path = REPO_ROOT,
    container_name: str = LOCAL_CONTAINER_NAME,
    hetzner_role: str = "lichess",
    runtime_env_name: str = "lichess.runtime.env",
    state_file_name: str = "lichess_hetzner_state.json",
) -> dict[str, Any]:
    """Stop local Lichess container and/or destroy live Hetzner Lichess VMs."""
    stopped_local = False
    destroyed_vms: list[str] = []

    if target in ("all", "local"):
        proc = subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, text=True)
        stopped_local = proc.returncode == 0
        runtime_env = repo_root / ".cesso" / runtime_env_name
        if runtime_env.exists():
            runtime_env.unlink()

    if target in ("all", "hetzner"):
        client = HetznerClient()
        vms = client.list_managed_servers(role=hetzner_role)
        ledger = BudgetLedger(repo_root / ".cesso" / "budget_ledger.jsonl")
        state_file = repo_root / ".cesso" / state_file_name
        meta: dict[str, Any] = {}
        if state_file.exists():
            meta = json.loads(state_file.read_text(encoding="utf-8"))

        for vm in vms:
            name = vm["name"]
            client.delete_server(name)
            destroyed_vms.append(name)
            if meta.get("name") == name and "started_at_utc" in meta:
                started = datetime.fromisoformat(meta["started_at_utc"])
                dur = max(1.0, (datetime.now(timezone.utc) - started).total_seconds())
                ledger.record_session(
                    server_name=name,
                    role=hetzner_role,
                    server_type=meta.get("server_type", "cx23"),
                    location=meta.get("location", "hel1"),
                    duration_seconds=dur,
                    hourly_eur=float(meta.get("hourly_eur", 0.00951)),
                )
        if state_file.exists():
            state_file.unlink()

    return {"stopped_local": stopped_local, "destroyed_hetzner_vms": destroyed_vms}
