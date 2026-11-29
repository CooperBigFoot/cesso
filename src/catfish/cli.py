"""Unified CLI for Catfish neural chess engine and isolated Lichess control."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess
from cesso.engine.position import PyPosition

from catfish.engine.nnue import NnueNetwork, default_weights_path
from catfish.engine.search import CatfishEngine
from catfish.uci import CatfishUciServer

BENCH_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
]


def _load_network(weights_path: str | None) -> NnueNetwork:
    p = Path(weights_path) if weights_path else default_weights_path()
    return NnueNetwork.from_file(str(p))


def _cmd_bench(args: argparse.Namespace) -> int:
    net = _load_network(args.weights)
    eng = CatfishEngine(network=net, hash_mb=args.hash, threads=args.threads, risk=args.risk)
    eng.set_ablation_flags(use_small_net=not args.no_small_net)
    total_nodes = 0
    t0 = time.perf_counter()
    for fen in BENCH_FENS:
        eng.clear_hash()
        res = eng.search_fen(fen, depth=args.depth)
        total_nodes += res["nodes"]
    dt = max(1e-6, time.perf_counter() - t0)
    nps = int(total_nodes / dt)
    print(
        f"catfish bench risk={args.risk} small_net={not args.no_small_net} "
        f"threads={args.threads} depth={args.depth} nodes={total_nodes} time_s={dt:.3f} nps={nps}"
    )
    return 0


def _cmd_perft(args: argparse.Namespace) -> int:
    pos = PyPosition(args.fen)
    t0 = time.perf_counter()
    nodes = pos.perft(args.depth)
    dt = max(1e-6, time.perf_counter() - t0)
    print(f"perft depth={args.depth} nodes={nodes} time_s={dt:.4f} nps={int(nodes / dt)}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    net = _load_network(args.weights)
    res = net.eval_fen(args.fen, include_policy=False)
    print(json.dumps(res, indent=2))
    return 0


def _parse_optional_rating_diff(val: str) -> int | None:
    if val.strip().lower() == "none":
        return None
    return int(val)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="catfish", description="Catfish neural chess engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("uci", help="Run Catfish UCI protocol loop")

    p_bench = sub.add_parser("bench", help="Run fixed-depth Catfish NPS benchmark")
    p_bench.add_argument("--depth", type=int, default=8)
    p_bench.add_argument("--threads", type=int, default=1)
    p_bench.add_argument("--hash", type=int, default=32)
    p_bench.add_argument("--risk", default="chaos_gambler")
    p_bench.add_argument("--weights", default=None)
    p_bench.add_argument("--no-small-net", action="store_true")

    p_perft = sub.add_parser("perft", help="Run perft node-count verification")
    p_perft.add_argument("--depth", type=int, default=5)
    p_perft.add_argument("--fen", default=None)

    p_eval = sub.add_parser("eval", help="Evaluate a FEN with Catfish Big+Small NNUE heads")
    p_eval.add_argument("--fen", default=chess.STARTING_FEN)
    p_eval.add_argument("--weights", default=None)

    p_li = sub.add_parser("lichess", help="Launch and control Catfish online on its own Lichess BOT account")
    li_sub = p_li.add_subparsers(dest="lichess_cmd", required=True)
    p_lup = li_sub.add_parser("up", help="Launch Catfish + lichess-bot online")
    p_lup.add_argument("--target", choices=["local", "hetzner"], default="local")
    p_lup.add_argument("--risk", default="disciplined_predator")
    p_lup.add_argument("--threads", type=int, default=1)
    p_lup.add_argument("--hash", type=int, default=128)
    p_lup.add_argument("--move-overhead", type=int, default=100)
    p_lup.add_argument("--no-ponder", action="store_true")
    p_lup.add_argument("--concurrency", type=int, default=1)
    p_lup.add_argument("--matchmaking", action="store_true")
    p_lup.add_argument("--mode", choices=["rated", "casual", "random"], default="rated")
    p_lup.add_argument("--min-rating", type=int, default=2200)
    p_lup.add_argument("--max-rating", type=int, default=2700)
    p_lup.add_argument("--rating-diff", type=_parse_optional_rating_diff, default=None)
    p_lup.add_argument("--type", dest="server_type", default=None)
    p_lup.add_argument("--location", default=None)

    p_lst = li_sub.add_parser("status", help="Show Catfish Lichess bot status")
    p_lst.add_argument("--target", choices=["all", "local", "hetzner"], default="all")

    p_lmm = li_sub.add_parser("matchmaking", help="Toggle automated Catfish bot matchmaking")
    grp = p_lmm.add_mutually_exclusive_group(required=True)
    grp.add_argument("--enable", action="store_true")
    grp.add_argument("--disable", action="store_true")
    p_lmm.add_argument("--target", choices=["local", "hetzner"], default="local")
    p_lmm.add_argument("--mode", choices=["rated", "casual", "random"], default=None)
    p_lmm.add_argument("--min-rating", type=int, default=2200)
    p_lmm.add_argument("--max-rating", type=int, default=2700)
    p_lmm.add_argument("--rating-diff", type=_parse_optional_rating_diff, default=None)

    p_llg = li_sub.add_parser("logs", help="View recent Catfish lichess-bot container logs")
    p_llg.add_argument("--target", choices=["local", "hetzner"], default="local")
    p_llg.add_argument("--tail", type=int, default=80)

    p_ldn = li_sub.add_parser("down", help="Take Catfish Lichess bot offline and tear down resources")
    p_ldn.add_argument("--target", choices=["all", "local", "hetzner"], default="all")

    args = parser.parse_args(argv)

    if args.command == "uci":
        return CatfishUciServer().run()
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "perft":
        return _cmd_perft(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "lichess":
        from cesso.lichess.controller import (
            lichess_down,
            lichess_logs,
            lichess_matchmaking,
            lichess_status,
            lichess_up,
        )

        catfish_ns = _catfish_lichess_namespace()
        if args.lichess_cmd == "up":
            res = lichess_up(
                target=args.target,
                profile=args.risk,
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
                **catfish_ns,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.lichess_cmd == "status":
            print(
                json.dumps(
                    lichess_status(
                        args.target,
                        container_name=catfish_ns["container_name"],
                        hetzner_role=catfish_ns["hetzner_role"],
                    ),
                    indent=2,
                )
            )
            return 0
        if args.lichess_cmd == "matchmaking":
            res = lichess_matchmaking(
                enable=args.enable,
                target=args.target,
                challenge_mode=args.mode,
                min_rating=args.min_rating,
                max_rating=args.max_rating,
                rating_diff=args.rating_diff,
                container_name=catfish_ns["container_name"],
                image_name=catfish_ns["image_name"],
                hetzner_role=catfish_ns["hetzner_role"],
                runtime_env_name=catfish_ns["runtime_env_name"],
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.lichess_cmd == "logs":
            print(
                lichess_logs(
                    args.target,
                    args.tail,
                    container_name=catfish_ns["container_name"],
                    hetzner_role=catfish_ns["hetzner_role"],
                )
            )
            return 0
        if args.lichess_cmd == "down":
            print(
                json.dumps(
                    lichess_down(
                        target=args.target,
                        container_name=catfish_ns["container_name"],
                        hetzner_role=catfish_ns["hetzner_role"],
                        runtime_env_name=catfish_ns["runtime_env_name"],
                        state_file_name=catfish_ns["state_file_name"],
                    ),
                    indent=2,
                )
            )
            return 0
    return 1


def _catfish_lichess_namespace() -> dict:
    return {
        "token_env_var": "CATFISH_LICHESS_BOT_TOKEN",
        "container_name": "catfish-lichess-bot",
        "image_name": "catfish-lichess:latest",
        "dockerfile": "Dockerfile.catfish",
        "hetzner_role": "catfish-lichess",
        "engine_name": "catfish-uci",
        "template_name": "catfish-lichess-bot.yml.template",
        "include_eval_profile": False,
        "risk_env_var": "CATFISH_RISK",
        "runtime_env_name": "catfish-lichess.runtime.env",
        "state_file_name": "catfish_lichess_hetzner_state.json",
    }


if __name__ == "__main__":
    sys.exit(main())
