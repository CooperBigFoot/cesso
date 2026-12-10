"""Unified CLI for cesso engine, data downloads, Hetzner benchmarks, and Lichess control."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from cesso.analysis.server import (
    DEFAULT_ANALYSIS_HOST,
    DEFAULT_ANALYSIS_PORT,
    AnalysisServer,
)
from cesso.cloud.benchmark import run_cloud_benchmark
from cesso.cloud.hetzner import HetznerClient
from cesso.cloud.ledger import BudgetLedger
from cesso.data_tools import download_books, download_syzygy
from cesso.engine.position import PyPosition
from cesso.engine.search import Engine
from cesso.lichess.controller import (
    lichess_down,
    lichess_logs,
    lichess_matchmaking,
    lichess_status,
    lichess_up,
)
from cesso.uci import UciServer
from cesso.viewer.server import ViewerServer

BENCH_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
]


def _cmd_bench(args: argparse.Namespace) -> int:
    eng = Engine(hash_mb=args.hash, threads=args.threads, profile=args.profile)
    total_nodes = 0
    t0 = time.perf_counter()
    for fen in BENCH_FENS:
        eng.clear_hash()
        res = eng.search_fen(fen, depth=args.depth)
        total_nodes += res["nodes"]
    dt = max(1e-6, time.perf_counter() - t0)
    nps = int(total_nodes / dt)
    print(
        f"bench profile={args.profile} threads={args.threads} depth={args.depth} "
        f"nodes={total_nodes} time_s={dt:.3f} nps={nps}"
    )
    return 0


def _cmd_perft(args: argparse.Namespace) -> int:
    pos = PyPosition(args.fen)
    t0 = time.perf_counter()
    nodes = pos.perft(args.depth)
    dt = max(1e-6, time.perf_counter() - t0)
    print(f"perft depth={args.depth} nodes={nodes} time_s={dt:.4f} nps={int(nodes / dt)}")
    return 0


def _parse_optional_rating_diff(val: str) -> int | None:
    if val.strip().lower() == "none":
        return None
    return int(val)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cesso", description="cesso chess engine & ops CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # uci
    sub.add_parser("uci", help="Run UCI protocol loop")

    # bench
    p_bench = sub.add_parser("bench", help="Run fixed-depth engine NPS benchmark")
    p_bench.add_argument("--depth", type=int, default=8)
    p_bench.add_argument("--threads", type=int, default=1)
    p_bench.add_argument("--hash", type=int, default=32)
    p_bench.add_argument("--profile", default="default")

    # perft
    p_perft = sub.add_parser("perft", help="Run perft node-count benchmark")
    p_perft.add_argument("--depth", type=int, default=5)
    p_perft.add_argument("--fen", default=None)

    # data
    p_data = sub.add_parser("data", help="Download opening books and Syzygy tablebases")
    data_sub = p_data.add_subparsers(dest="data_cmd", required=True)
    p_db = data_sub.add_parser("download-books", help="Download Polyglot .bin opening books")
    p_db.add_argument("--dest", default="data/openings")
    p_db.add_argument("--books", nargs="*", default=None)
    p_ds = data_sub.add_parser("download-syzygy", help="Download 3-4-5 piece Syzygy tablebases")
    p_ds.add_argument("--dest", default="data/tablebases/syzygy")
    p_ds.add_argument("--wdl-only", action="store_true")

    # cloud
    p_cloud = sub.add_parser("cloud", help="Ephemeral Hetzner Cloud benchmarking & budget")
    cloud_sub = p_cloud.add_subparsers(dest="cloud_cmd", required=True)
    p_cb = cloud_sub.add_parser("bench", help="Run batched benchmarks on an ephemeral Hetzner VM")
    p_cb.add_argument("--profiles", nargs="+", default=["sharp", "asymmetric", "storm"])
    p_cb.add_argument("--ab-rounds", type=int, default=30)
    p_cb.add_argument("--sf-elos", nargs="*", type=int, default=[1800, 2000, 2200])
    p_cb.add_argument("--sf-rounds", type=int, default=20)
    p_cb.add_argument("--no-rust", action="store_true")
    p_cb.add_argument("--rust-rounds", type=int, default=20)
    p_cb.add_argument("--tc", default="8+0.08")
    p_cb.add_argument("--hash", type=int, default=32)
    p_cb.add_argument("--threads", type=int, default=1)
    p_cb.add_argument("--baseline-ref", default=None)
    p_cb.add_argument("--baseline-profile", default="vanguard")
    p_cb.add_argument("--no-ladder-both", action="store_true")
    p_cb.add_argument("--ledger-path", default=None)
    p_cb.add_argument("--out-dir", default=None)
    p_cb.add_argument("--no-docker", action="store_true")
    p_cb.add_argument("--type", dest="server_type", default=None)
    p_cb.add_argument("--location", default=None)
    p_cbg = cloud_sub.add_parser("budget", help="Show cumulative Hetzner Cloud spend ledger")
    p_cbg.add_argument("--ledger-path", default=None)
    cloud_sub.add_parser("status", help="List active Hetzner servers managed by cesso")
    p_cc = cloud_sub.add_parser("cleanup", help="Destroy lingering Hetzner servers for a role")
    p_cc.add_argument("--role", default="benchmark", choices=["benchmark", "lichess"])

    # lichess
    p_li = sub.add_parser("lichess", help="Launch and control cesso online on Lichess")
    li_sub = p_li.add_subparsers(dest="lichess_cmd", required=True)
    p_lup = li_sub.add_parser("up", help="Launch cesso + lichess-bot online")
    p_lup.add_argument("--target", choices=["local", "hetzner"], default="local")
    p_lup.add_argument("--profile", default="default")
    p_lup.add_argument("--threads", type=int, default=1)
    p_lup.add_argument("--hash", type=int, default=128)
    p_lup.add_argument("--move-overhead", type=int, default=100)
    p_lup.add_argument("--no-ponder", action="store_true", help="Disable thinking on opponent time")
    p_lup.add_argument("--concurrency", type=int, default=1)
    p_lup.add_argument("--matchmaking", action="store_true")
    p_lup.add_argument("--mode", choices=["rated", "casual", "random"], default="rated")
    p_lup.add_argument("--min-rating", type=int, default=2200)
    p_lup.add_argument("--max-rating", type=int, default=2600)
    p_lup.add_argument("--rating-diff", type=_parse_optional_rating_diff, default=None)
    p_lup.add_argument("--type", dest="server_type", default=None)
    p_lup.add_argument("--location", default=None)

    p_lst = li_sub.add_parser("status", help="Show Lichess bot status")
    p_lst.add_argument("--target", choices=["all", "local", "hetzner"], default="all")

    p_lmm = li_sub.add_parser("matchmaking", help="Toggle automated bot matchmaking")
    grp = p_lmm.add_mutually_exclusive_group(required=True)
    grp.add_argument("--enable", action="store_true")
    grp.add_argument("--disable", action="store_true")
    p_lmm.add_argument("--target", choices=["local", "hetzner"], default="local")
    p_lmm.add_argument("--mode", choices=["rated", "casual", "random"], default=None)
    p_lmm.add_argument("--min-rating", type=int, default=2200)
    p_lmm.add_argument("--max-rating", type=int, default=2600)
    p_lmm.add_argument("--rating-diff", type=_parse_optional_rating_diff, default=None)

    p_llg = li_sub.add_parser("logs", help="View recent lichess-bot container logs")
    p_llg.add_argument("--target", choices=["local", "hetzner"], default="local")
    p_llg.add_argument("--tail", type=int, default=80)

    p_ldn = li_sub.add_parser("down", help="Take Lichess bot offline and tear down resources")
    p_ldn.add_argument("--target", choices=["all", "local", "hetzner"], default="all")

    p_viewer = sub.add_parser("viewer", help="Serve the isolated live benchmark tournament viewer")
    p_viewer.add_argument("--host", default="127.0.0.1")
    p_viewer.add_argument("--port", type=int, default=8765)
    p_viewer.add_argument("--benchmarks-dir", default=".cesso/benchmarks")

    p_analyze = sub.add_parser("analyze", help="Serve the local Vanguard (vanguard-v2) Chrome analysis bridge")
    p_analyze.add_argument("--host", default=DEFAULT_ANALYSIS_HOST)
    p_analyze.add_argument("--port", type=int, default=DEFAULT_ANALYSIS_PORT)
    p_analyze.add_argument("--threads", type=int, default=2)
    p_analyze.add_argument("--hash", type=int, default=128)

    args = parser.parse_args(argv)

    if args.command == "uci":
        return UciServer().run()
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "perft":
        return _cmd_perft(args)
    if args.command == "data":
        if args.data_cmd == "download-books":
            files = download_books(args.dest, args.books)
            print(json.dumps({"downloaded_books": [str(f) for f in files]}, indent=2))
            return 0
        if args.data_cmd == "download-syzygy":
            files = download_syzygy(args.dest, wdl_only=args.wdl_only)
            print(json.dumps({"downloaded_syzygy_files": len(files)}, indent=2))
            return 0
    if args.command == "cloud":
        if args.cloud_cmd == "bench":
            res = run_cloud_benchmark(
                profiles=args.profiles,
                ab_rounds=args.ab_rounds,
                stockfish_elos=args.sf_elos,
                sf_rounds=args.sf_rounds,
                vs_rust=not args.no_rust,
                rust_rounds=args.rust_rounds,
                tc=args.tc,
                hash_mb=args.hash,
                threads=args.threads,
                baseline_ref=args.baseline_ref,
                baseline_profile=args.baseline_profile,
                ladder_both=not args.no_ladder_both,
                verify_docker=not args.no_docker,
                preferred_type=args.server_type,
                preferred_location=args.location,
                ledger_path=Path(args.ledger_path) if args.ledger_path else None,
                out_dir=Path(args.out_dir) if args.out_dir else None,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.cloud_cmd == "budget":
            lp = Path(args.ledger_path) if args.ledger_path else None
            ledger = BudgetLedger(lp) if lp else BudgetLedger()
            print(json.dumps(ledger.summary(), indent=2))
            return 0
        if args.cloud_cmd == "status":
            print(json.dumps(HetznerClient().list_managed_servers(), indent=2))
            return 0
        if args.cloud_cmd == "cleanup":
            deleted = HetznerClient().cleanup_role(args.role)
            print(json.dumps({"deleted": deleted}, indent=2))
            return 0
    if args.command == "lichess":
        if args.lichess_cmd == "up":
            res = lichess_up(
                target=args.target,
                profile=args.profile,
                threads=args.threads,
                hash_mb=args.hash,
                move_overhead_ms=args.move_overhead,
                ponder=not args.no_ponder,
                concurrency=args.concurrency,
                matchmaking=args.matchmaking,
                challenge_mode=args.mode,
                min_rating=args.min_rating,
                max_rating=args.max_rating,
                rating_diff=args.rating_diff,
                preferred_type=args.server_type,
                preferred_location=args.location,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.lichess_cmd == "status":
            print(json.dumps(lichess_status(args.target), indent=2))
            return 0
        if args.lichess_cmd == "matchmaking":
            res = lichess_matchmaking(
                enable=args.enable,
                target=args.target,
                challenge_mode=args.mode,
                min_rating=args.min_rating,
                max_rating=args.max_rating,
                rating_diff=args.rating_diff,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.lichess_cmd == "logs":
            print(lichess_logs(args.target, args.tail))
            return 0
        if args.lichess_cmd == "down":
            print(json.dumps(lichess_down(target=args.target), indent=2))
            return 0

    if args.command == "viewer":
        server = ViewerServer(
            benchmarks_dir=args.benchmarks_dir,
            host=args.host,
            port=args.port,
        )
        print(f"Cesso viewer listening at http://{args.host}:{server.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
        return 0

    if args.command == "analyze":
        server = AnalysisServer(
            host=args.host,
            port=args.port,
            hash_mb=args.hash,
            threads=args.threads,
        )
        print(
            f"Vanguard (vanguard-v2) analysis bridge listening at http://{args.host}:{server.port}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
