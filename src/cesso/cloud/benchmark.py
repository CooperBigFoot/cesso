"""Batched ephemeral Hetzner Cloud benchmark orchestrator for cesso."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from collections import Counter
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


def _create_git_ref_tarball(repo_root: Path, ref: str, dest_tar: Path) -> str:
    """Create a tar.gz archive of a git ref and return its resolved commit SHA."""
    chk = subprocess.run(
        ["git", "rev-parse", "--verify", ref],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        raise RuntimeError(f"Git ref '{ref}' not found in {repo_root}: {chk.stderr.strip()}")
    sha = chk.stdout.strip()
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(dest_tar), sha],
        cwd=str(repo_root),
        check=True,
    )
    return sha


def _create_rust_archive_tarball(repo_root: Path, dest_tar: Path) -> bool:
    """Create tarball of archived Rust baseline (tag v0.1.45) if tag exists locally."""
    try:
        _create_git_ref_tarball(repo_root, "v0.1.45", dest_tar)
        return True
    except RuntimeError:
        return False


def _format_cesso_engine_opts(
    cmd_path: str,
    name: str,
    profile: str,
    *,
    hash_mb: int = 32,
    threads: int = 1,
) -> str:
    return (
        f"-engine cmd={cmd_path} name={name} "
        f"option.Hash={hash_mb} option.Threads={threads} option.EvalProfile={profile}"
    )


def _format_stockfish_engine_opts(
    sf_bin: str,
    elo: int,
    *,
    hash_mb: int = 32,
    threads: int = 1,
) -> str:
    return (
        f"-engine cmd={sf_bin} name=sf-{elo} "
        f"option.Threads={threads} option.Hash={hash_mb} "
        f"option.UCI_LimitStrength=true option.UCI_Elo={elo}"
    )


def verify_pgn_identities(pgn_text: str, expected_names: set[str]) -> dict[str, Any]:
    """Verify PGN White/Black tags match the expected engine names."""
    whites: Counter[str] = Counter()
    blacks: Counter[str] = Counter()
    for side, name in re.findall(r'^\[(White|Black)\s+"([^"]+)"\]', pgn_text, re.MULTILINE):
        if side == "White":
            whites[name] += 1
        else:
            blacks[name] += 1
    total_w = sum(whites.values())
    total_b = sum(blacks.values())
    seen = set(whites) | set(blacks)
    ok = total_w > 0 and total_w == total_b and seen == expected_names
    return {
        "ok": ok,
        "games": total_w,
        "white_counts": dict(whites),
        "black_counts": dict(blacks),
        "balanced_colors": dict(whites) == dict(blacks),
    }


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
    hash_mb: int = 32,
    threads: int = 1,
    baseline_ref: str | None = None,
    baseline_profile: str = "vanguard",
    ladder_both: bool = True,
    verify_docker: bool = True,
    preferred_type: str | None = None,
    preferred_location: str | None = None,
    ledger_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Provision one ephemeral Hetzner VM, run batched benchmarks, pull results, and destroy VM."""
    profiles = profiles or ["sharp", "asymmetric", "storm"]
    stockfish_elos = stockfish_elos if stockfish_elos is not None else [1800, 2000, 2200]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    local_out_dir = Path(out_dir) if out_dir is not None else (repo_root / ".cesso" / "benchmarks" / run_id)
    local_out_dir.mkdir(parents=True, exist_ok=True)

    ledger = BudgetLedger(ledger_path if ledger_path is not None else (repo_root / ".cesso" / "budget_ledger.jsonl"))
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
        "hash_mb": hash_mb,
        "threads": threads,
        "profiles": profiles,
        "baseline_ref": baseline_ref,
        "baseline_profile": baseline_profile if baseline_ref else None,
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

            # Optionally build pinned baseline ref in its own isolated checkout + venv
            baseline_sha: str | None = None
            if baseline_ref:
                with tempfile.TemporaryDirectory() as tmpb:
                    base_tar = Path(tmpb) / "cesso-baseline.tar.gz"
                    baseline_sha = _create_git_ref_tarball(repo_root, baseline_ref, base_tar)
                    subprocess.run(
                        [
                            "scp",
                            "-o", "StrictHostKeyChecking=no",
                            "-o", "UserKnownHostsFile=/dev/null",
                            str(base_tar),
                            f"root@{srv.ip}:/root/cesso-baseline.tar.gz",
                        ],
                        check=True,
                    )
                ssh_run(
                    srv.ip,
                    "export PATH=/root/.local/bin:$PATH && "
                    "rm -rf /root/cesso-baseline && mkdir -p /root/cesso-baseline && "
                    "tar -xzf /root/cesso-baseline.tar.gz -C /root/cesso-baseline && "
                    "cd /root/cesso-baseline && "
                    "uv python install 3.12 && "
                    "uv sync --extra dev --no-install-project && "
                    "uv sync --extra dev --no-build-isolation && "
                    "uv run --no-sync python setup.py build_ext --inplace && "
                    "cat << 'EOF' > /root/tools/cesso-baseline-uci.sh\n"
                    "#!/usr/bin/env bash\n"
                    "exec /root/cesso-baseline/.venv/bin/python -m cesso.uci\n"
                    "EOF\n"
                    "chmod +x /root/tools/cesso-baseline-uci.sh",
                )
                summary["baseline_sha"] = baseline_sha

            sf_bin_proc = ssh_run(srv.ip, "command -v stockfish || echo /usr/games/stockfish")
            sf_bin = sf_bin_proc.stdout.strip().splitlines()[-1]

            # Capture engine UCI identities and binary hashes before matches
            id_cmds = [
                "echo '=== candidate ===' && printf 'uci\\nquit\\n' | /root/tools/cesso-uci.sh | grep '^id '",
                f"echo '=== stockfish ===' && sha256sum {shlex.quote(sf_bin)} && printf 'uci\\nquit\\n' | {shlex.quote(sf_bin)} | grep '^id '",
            ]
            if baseline_ref:
                id_cmds.append(
                    "echo '=== baseline ===' && printf 'uci\\nquit\\n' | /root/tools/cesso-baseline-uci.sh | grep '^id '"
                )
            id_proc = ssh_run(srv.ip, " && ".join(id_cmds))
            summary["engine_identities"] = id_proc.stdout.strip()

            # 1. NPS & depth benchmark
            bench_cmds = [
                f"cd /root/cesso && /root/cesso/.venv/bin/python -m cesso bench --depth 9 --threads 1 --hash {hash_mb} --profile {shlex.quote(profiles[0])} > /root/results/nps_bench.txt",
                f"/root/cesso/.venv/bin/python -m cesso bench --depth 9 --threads $(nproc) --hash {hash_mb} --profile {shlex.quote(profiles[0])} >> /root/results/nps_bench.txt",
            ]
            if baseline_ref:
                bench_cmds.append(
                    f"cd /root/cesso-baseline && /root/cesso-baseline/.venv/bin/python -m cesso bench --depth 9 --threads 1 --hash {hash_mb} --profile {shlex.quote(baseline_profile)} >> /root/results/nps_bench.txt"
                )
                bench_cmds.append(
                    f"/root/cesso-baseline/.venv/bin/python -m cesso bench --depth 9 --threads $(nproc) --hash {hash_mb} --profile {shlex.quote(baseline_profile)} >> /root/results/nps_bench.txt"
                )
            bench_cmds.append("cat /root/results/nps_bench.txt")
            bench_proc = ssh_run(srv.ip, " && ".join(bench_cmds))
            summary["nps_bench"] = bench_proc.stdout.strip()

            # Helper to run a fastchess match and verify PGN player identities
            pgn_checks: dict[str, Any] = {}

            def run_fastchess(
                match_name: str,
                eng1_opts: str,
                eng2_opts: str,
                rounds: int,
                expected_names: set[str],
                concurrency: str = "$(nproc)",
            ) -> str:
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
                pgn_proc = ssh_run(
                    srv.ip,
                    f"grep -E '^\\[(White|Black) ' /root/results/{match_name}.pgn || true",
                    check=False,
                )
                pgn_checks[match_name] = verify_pgn_identities(pgn_proc.stdout, expected_names)
                return res.stdout

            # 2. A/B Self-play: pinned baseline vs candidate (if baseline_ref) + classic comparisons
            ab_results: dict[str, str] = {}
            if baseline_ref:
                for prof in profiles:
                    cand_name = f"cesso-{prof}"
                    base_name = f"cesso-{baseline_profile}-baseline"
                    e1 = _format_cesso_engine_opts(
                        "/root/tools/cesso-uci.sh", cand_name, prof, hash_mb=hash_mb, threads=threads
                    )
                    e2 = _format_cesso_engine_opts(
                        "/root/tools/cesso-baseline-uci.sh",
                        base_name,
                        baseline_profile,
                        hash_mb=hash_mb,
                        threads=threads,
                    )
                    ab_results[f"{prof}_vs_baseline"] = run_fastchess(
                        f"ab_{prof}_vs_baseline", e1, e2, ab_rounds, {cand_name, base_name}
                    )
            else:
                for prof in profiles:
                    cand_name = f"cesso-{prof}"
                    e1 = _format_cesso_engine_opts(
                        "/root/tools/cesso-uci.sh", cand_name, prof, hash_mb=hash_mb, threads=threads
                    )
                    e2 = _format_cesso_engine_opts(
                        "/root/tools/cesso-uci.sh", "cesso-classic", "classic", hash_mb=hash_mb, threads=threads
                    )
                    ab_results[f"{prof}_vs_classic"] = run_fastchess(
                        f"ab_{prof}_vs_classic", e1, e2, ab_rounds, {cand_name, "cesso-classic"}
                    )
                if len(profiles) == 2:
                    n0, n1 = f"cesso-{profiles[0]}", f"cesso-{profiles[1]}"
                    e1 = _format_cesso_engine_opts(
                        "/root/tools/cesso-uci.sh", n0, profiles[0], hash_mb=hash_mb, threads=threads
                    )
                    e2 = _format_cesso_engine_opts(
                        "/root/tools/cesso-uci.sh", n1, profiles[1], hash_mb=hash_mb, threads=threads
                    )
                    ab_results[f"{profiles[0]}_vs_{profiles[1]}"] = run_fastchess(
                        f"ab_{profiles[0]}_vs_{profiles[1]}", e1, e2, ab_rounds, {n0, n1}
                    )
            summary["ab_results"] = ab_results

            # 3. Matches vs capped-Elo Stockfish (candidate and, when pinned, baseline too)
            sf_results: dict[str, str] = {}
            best_prof = profiles[0]
            cand_name = f"cesso-{best_prof}"
            for elo in stockfish_elos:
                e1 = _format_cesso_engine_opts(
                    "/root/tools/cesso-uci.sh", cand_name, best_prof, hash_mb=hash_mb, threads=threads
                )
                e2 = _format_stockfish_engine_opts(sf_bin, elo, hash_mb=hash_mb, threads=threads)
                sf_results[f"{best_prof}_vs_sf_{elo}"] = run_fastchess(
                    f"vs_sf_{elo}_{best_prof}", e1, e2, sf_rounds, {cand_name, f"sf-{elo}"}
                )
                if baseline_ref and ladder_both:
                    base_name = f"cesso-{baseline_profile}-baseline"
                    eb = _format_cesso_engine_opts(
                        "/root/tools/cesso-baseline-uci.sh",
                        base_name,
                        baseline_profile,
                        hash_mb=hash_mb,
                        threads=threads,
                    )
                    sf_results[f"baseline_vs_sf_{elo}"] = run_fastchess(
                        f"vs_sf_{elo}_baseline", eb, e2, sf_rounds, {base_name, f"sf-{elo}"}
                    )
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
                        rust_cand = f"cesso-py-{best_prof}"
                        e1 = _format_cesso_engine_opts(
                            "/root/tools/cesso-uci.sh", rust_cand, best_prof, hash_mb=hash_mb, threads=threads
                        )
                        e_hce = f"-engine cmd=/root/tools/cesso-rust-hce name=cesso-rust-v0.1.45-hce option.Hash={hash_mb} option.Threads={threads}"
                        e_nnue = f"-engine cmd=/root/tools/cesso-rust-nnue name=cesso-rust-v0.1.45-nnue option.Hash={hash_mb} option.Threads={threads}"
                        rust_results["vs_rust_hce"] = run_fastchess(
                            "vs_rust_hce", e1, e_hce, rust_rounds, {rust_cand, "cesso-rust-v0.1.45-hce"}
                        )
                        rust_results["vs_rust_nnue"] = run_fastchess(
                            "vs_rust_nnue", e1, e_nnue, rust_rounds, {rust_cand, "cesso-rust-v0.1.45-nnue"}
                        )
                        summary["rust_results"] = rust_results
            summary["pgn_identity_check"] = pgn_checks

            # 5. Docker image build & dry config/UCI verification (no live token connection)
            if verify_docker:
                docker_check_script = (
                    "cd /root/cesso && "
                    "(docker build -t cesso-lichess:bench . > /root/results/docker_build.log 2>&1 || "
                    "{ tail -n 40 /root/results/docker_build.log >&2; exit 1; }) && "
                    "docker run --rm --entrypoint /bin/sh "
                    "-e LICHESS_BOT_TOKEN=lip_dry_validation_token_0000 "
                    "cesso-lichess:bench -c '"
                    "PYTHONPATH=/opt/cesso/src python3 -m cesso.lichess.config --output /lichess-bot/config.yml && "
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
