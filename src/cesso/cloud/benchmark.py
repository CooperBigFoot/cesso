"""Batched ephemeral Hetzner Cloud benchmark orchestrator for cesso."""

from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cesso.cloud.hetzner import (
    HetznerClient,
    ServerSpec,
    rsync_pull,
    rsync_push,
    ssh_run,
    wait_for_ssh,
)
from cesso.cloud.ledger import BudgetLedger

REPO_ROOT = Path(__file__).resolve().parents[3]


def _create_rust_archive_tarball(repo_root: Path, dest_tar: Path) -> bool:
    """Create tarball of archived Rust baseline (tag v0.1.45) if tag exists locally."""
    chk = subprocess.run(
        ["git", "rev-parse", "--verify", "v0.1.45"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        return False
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(dest_tar), "v0.1.45"],
        cwd=str(repo_root),
        check=True,
    )
    return True


def run_cloud_benchmark(
    *,
    repo_root: Path = REPO_ROOT,
    profiles: list[str] | None = None,
    ab_rounds: int = 30,
    stockfish_elos: list[int] | None = None,
    sf_rounds: int = 20,
    vs_rust: bool = True,
    rust_rounds: int = 20,
    tc: str = "8+0.08",
    verify_docker: bool = True,
    preferred_type: str | None = None,
    preferred_location: str | None = None,
) -> dict[str, Any]:
    """Provision one ephemeral Hetzner VM, run batched benchmarks, pull results, and destroy VM."""
    profiles = profiles or ["sharp", "asymmetric", "storm"]
    stockfish_elos = stockfish_elos if stockfish_elos is not None else [1800, 2000, 2200]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    local_out_dir = repo_root / ".cesso" / "benchmarks" / run_id
    local_out_dir.mkdir(parents=True, exist_ok=True)

    ledger = BudgetLedger(repo_root / ".cesso" / "budget_ledger.jsonl")
    client = HetznerClient()
    candidates = client.build_candidates(
        "benchmark",
        preferred_type=preferred_type,
        preferred_location=preferred_location,
    )
    spec = ServerSpec(
        name=f"cesso-bench-{run_id}",
        role="benchmark",
        candidates=[(t, loc) for t, loc, _, _ in candidates],
        labels={"run-id": run_id},
    )

    summary: dict[str, Any] = {
        "run_id": run_id,
        "tc": tc,
        "profiles": profiles,
        "stockfish_elos": stockfish_elos,
        "vs_rust": vs_rust,
    }

    with client.ephemeral_server(spec, ledger=ledger) as srv:
        summary["server"] = {
            "name": srv.name,
            "type": srv.server_type,
            "location": srv.location,
            "arch": srv.architecture,
            "ip": srv.ip,
        }
        wait_for_ssh(srv.ip, timeout=240)
        try:
            ssh_run(
                srv.ip,
                "mkdir -p /root/cesso /root/results /root/tools && "
                "export DEBIAN_FRONTEND=noninteractive && "
                "apt-get update -qq && "
                "apt-get install -y -qq build-essential git curl rsync python3-venv stockfish ca-certificates"
                + (" docker.io" if verify_docker else ""),
            )

            # Install uv + build fastchess once on the VM
            ssh_run(
                srv.ip,
                "curl -LsSf https://astral.sh/uv/install.sh | sh && "
                "export PATH=/root/.local/bin:$PATH && "
                "if [ ! -x /root/tools/fastchess/fastchess ]; then "
                "  git clone --depth 1 https://github.com/Disservin/fastchess /root/tools/fastchess && "
                "  make -C /root/tools/fastchess -j$(nproc); "
                "fi",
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
                    "data/openings",
                    "data/tablebases",
                ],
            )

            # Build cesso Python 3.12 + Cython -O3 extensions
            ssh_run(
                srv.ip,
                "export PATH=/root/.local/bin:$PATH && "
                "cd /root/cesso && "
                "uv python install 3.12 && "
                "uv sync --extra dev --no-install-project && "
                "uv sync --extra dev --no-build-isolation && "
                "uv run --no-sync python setup.py build_ext --inplace && "
                "uv run --no-sync pytest -q --ignore=tests/test_repo_constraints.py",
            )

            # Create UCI wrapper script for fastchess
            ssh_run(
                srv.ip,
                "cat << 'EOF' > /root/tools/cesso-uci.sh\n"
                "#!/usr/bin/env bash\n"
                "exec /root/cesso/.venv/bin/python -m cesso.uci\n"
                "EOF\n"
                "chmod +x /root/tools/cesso-uci.sh",
            )

            # 1. NPS & depth benchmark
            bench_proc = ssh_run(
                srv.ip,
                "cd /root/cesso && /root/cesso/.venv/bin/python -m cesso bench --depth 9 --threads 1 > /root/results/nps_bench.txt && "
                "/root/cesso/.venv/bin/python -m cesso bench --depth 9 --threads $(nproc) >> /root/results/nps_bench.txt && "
                "cat /root/results/nps_bench.txt",
            )
            summary["nps_bench"] = bench_proc.stdout.strip()

            # Helper to run a fastchess match
            def run_fastchess(match_name: str, eng1_opts: str, eng2_opts: str, rounds: int, concurrency: str = "$(nproc)") -> str:
                cmd = (
                    f"cd /root/cesso && "
                    f"CONC={concurrency}; "
                    f"/root/tools/fastchess/fastchess "
                    f"{eng1_opts} {eng2_opts} "
                    f"-each tc={shlex.quote(tc)} "
                    f"-openings file=openings/benchmark_suite.epd format=epd order=sequential "
                    f"-repeat -rounds {rounds} -games 2 -concurrency $CONC "
                    f"-pgnout file=/root/results/{match_name}.pgn "
                    f"-recover > /root/results/{match_name}.log 2>&1 || true; "
                    f"tail -n 35 /root/results/{match_name}.log"
                )
                res = ssh_run(srv.ip, cmd)
                return res.stdout

            # 2. A/B Self-play: each candidate vs classic baseline (+ head-to-head if 2 candidates)
            ab_results: dict[str, str] = {}
            for prof in profiles:
                e1 = f"-engine cmd=/root/tools/cesso-uci.sh name=cesso-{prof} option.Hash=32 option.Threads=1 option.EvalProfile={prof}"
                e2 = "-engine cmd=/root/tools/cesso-uci.sh name=cesso-classic option.Hash=32 option.Threads=1 option.EvalProfile=classic"
                ab_results[f"{prof}_vs_classic"] = run_fastchess(f"ab_{prof}_vs_classic", e1, e2, ab_rounds)
            if len(profiles) == 2:
                e1 = f"-engine cmd=/root/tools/cesso-uci.sh name=cesso-{profiles[0]} option.Hash=32 option.Threads=1 option.EvalProfile={profiles[0]}"
                e2 = f"-engine cmd=/root/tools/cesso-uci.sh name=cesso-{profiles[1]} option.Hash=32 option.Threads=1 option.EvalProfile={profiles[1]}"
                ab_results[f"{profiles[0]}_vs_{profiles[1]}"] = run_fastchess(
                    f"ab_{profiles[0]}_vs_{profiles[1]}", e1, e2, ab_rounds
                )
            summary["ab_results"] = ab_results

            # 3. Matches vs capped-Elo Stockfish
            sf_results: dict[str, str] = {}
            sf_bin_proc = ssh_run(srv.ip, "command -v stockfish || echo /usr/games/stockfish")
            sf_bin = sf_bin_proc.stdout.strip().splitlines()[-1]
            best_prof = profiles[0]
            for elo in stockfish_elos:
                e1 = f"-engine cmd=/root/tools/cesso-uci.sh name=cesso-{best_prof} option.Hash=32 option.Threads=1 option.EvalProfile={best_prof}"
                e2 = f"-engine cmd={sf_bin} name=sf-{elo} option.Threads=1 option.UCI_LimitStrength=true option.UCI_Elo={elo}"
                sf_results[f"vs_sf_{elo}"] = run_fastchess(f"vs_sf_{elo}", e1, e2, sf_rounds)
            summary["stockfish_results"] = sf_results

            # 4. Matches vs archived Rust v0.1.45 (HCE and NNUE)
            if vs_rust:
                with tempfile.TemporaryDirectory() as tmpd:
                    tar_path = Path(tmpd) / "cesso-v0.1.45.tar.gz"
                    if _create_rust_archive_tarball(repo_root, tar_path):
                        subprocess.run(
                            [
                                "scp",
                                "-o", "StrictHostKeyChecking=no",
                                "-o", "UserKnownHostsFile=/dev/null",
                                str(tar_path),
                                f"root@{srv.ip}:/root/cesso-v0.1.45.tar.gz",
                            ],
                            check=True,
                        )
                        ssh_run(
                            srv.ip,
                            "mkdir -p /root/cesso-rust && tar -xzf /root/cesso-v0.1.45.tar.gz -C /root/cesso-rust && "
                            "if [ ! -x /root/.cargo/bin/cargo ]; then "
                            "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; "
                            "fi && "
                            "export PATH=/root/.cargo/bin:$PATH && "
                            "cd /root/cesso-rust && "
                            "cargo build --release && "
                            "cp target/release/cesso /root/tools/cesso-rust-hce && "
                            "cargo build --release --no-default-features --features nnue && "
                            "cp target/release/cesso /root/tools/cesso-rust-nnue",
                        )
                        rust_results: dict[str, str] = {}
                        e1 = f"-engine cmd=/root/tools/cesso-uci.sh name=cesso-py-{best_prof} option.Hash=32 option.Threads=1 option.EvalProfile={best_prof}"
                        e_hce = "-engine cmd=/root/tools/cesso-rust-hce name=cesso-rust-v0.1.45-hce option.Hash=32 option.Threads=1"
                        e_nnue = "-engine cmd=/root/tools/cesso-rust-nnue name=cesso-rust-v0.1.45-nnue option.Hash=32 option.Threads=1"
                        rust_results["vs_rust_hce"] = run_fastchess("vs_rust_hce", e1, e_hce, rust_rounds)
                        rust_results["vs_rust_nnue"] = run_fastchess("vs_rust_nnue", e1, e_nnue, rust_rounds)
                        summary["rust_results"] = rust_results

            # 5. Docker image build & dry config/UCI verification (no live token connection)
            if verify_docker:
                docker_check_script = (
                    "cd /root/cesso && "
                    "(docker build -t cesso-lichess:bench . > /root/results/docker_build.log 2>&1 || "
                    "{ tail -n 40 /root/results/docker_build.log >&2; exit 1; }) && "
                    "docker run --rm --entrypoint /bin/sh "
                    "-e LICHESS_BOT_TOKEN=lip_dry_validation_token_0000 "
                    "cesso-lichess:bench -c '"
                    "python3 -m cesso.lichess.config --output /lichess-bot/config.yml && "
                    "python3 -c \"from lib.config import load_config; cfg = load_config(\\\"/lichess-bot/config.yml\\\"); assert cfg.engine.ponder is True; print(\\\"CONFIG_VALIDATED\\\")\" && "
                    "printf \"uci\\nisready\\nquit\\n\" | /opt/cesso/.venv/bin/cesso-uci | grep -q uciok && "
                    "echo DOCKER_DRY_OK'"
                )
                docker_proc = ssh_run(srv.ip, docker_check_script)
                summary["docker_verify"] = docker_proc.stdout.strip()
        finally:
            try:
                rsync_pull(srv.ip, "/root/results", local_out_dir)
            except Exception:
                pass

    remaining_vms = client.list_managed_servers(role="benchmark")
    summary["remaining_benchmark_vms"] = len(remaining_vms)
    summary["budget_summary"] = ledger.summary()
    (local_out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
