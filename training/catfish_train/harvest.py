"""Adversarial harvester extracting Catfish collapses and opponent blitz blunders from PGNs."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from pathlib import Path

import chess
import chess.pgn

from catfish_train.relabel import _parse_multipv_lines, _UciProc, relabel_fens


def _scan_game_chunk(args: tuple[list[tuple[str, str]], str, str, int]) -> list[dict]:
    games_text, catfish_prefix, sf_bin, scan_nodes = args
    sf = _UciProc(sf_bin, hash_mb=16, show_wdl=False, multipv=1)
    harvested: list[dict] = []
    rng = random.Random(77)

    try:
        for pgn_str, _tag in games_text:
            import io

            game = chess.pgn.read_game(io.StringIO(pgn_str))
            if game is None:
                continue
            hdr = game.headers
            white = hdr.get("White", "")
            black = hdr.get("Black", "")
            res = hdr.get("Result", "*")
            catfish_side: chess.Color | None = None
            if white.startswith(catfish_prefix):
                catfish_side = chess.WHITE
            elif black.startswith(catfish_prefix):
                catfish_side = chess.BLACK
            else:
                continue

            catfish_lost = (res == "0-1" and catfish_side == chess.WHITE) or (res == "1-0" and catfish_side == chess.BLACK)

            node = game
            prev_white_cp: int | None = None
            prev_fen: str | None = None
            ply = 0
            while node.variations:
                next_node = node.variation(0)
                board = node.board()
                ply += 1
                n_pieces = len(board.piece_map())
                if 12 <= ply <= 84 and n_pieces >= 10:
                    cur_fen = board.fen()
                    info = _parse_multipv_lines(sf.search_nodes(cur_fen, scan_nodes))
                    cur_stm_cp = info[1][0] if 1 in info else None
                    if cur_stm_cp is not None:
                        cur_white_cp = cur_stm_cp if board.turn == chess.WHITE else -cur_stm_cp
                        if prev_white_cp is not None and prev_fen is not None:
                            mover_side = not board.turn
                            mover_drop = (
                                (prev_white_cp - cur_white_cp)
                                if mover_side == chess.WHITE
                                else (cur_white_cp - prev_white_cp)
                            )
                            mover_was_catfish = mover_side == catfish_side
                            if mover_was_catfish and (
                                mover_drop >= 90
                                or (catfish_lost and abs(cur_white_cp) <= 250 and rng.random() < 0.35)
                            ):
                                # Catfish collapse or losing middlegame transition: patch blind spot!
                                harvested.append({"fen": prev_fen, "boost_cliff": 80, "weight": 4.0})
                                harvested.append({"fen": cur_fen, "boost_cliff": 40, "weight": 2.5})
                            elif (not mover_was_catfish) and mover_drop >= 90:
                                # Opponent blitz blunder: reinforce cliff & mirage trap patterns!
                                harvested.append({"fen": prev_fen, "boost_cliff": 200, "weight": 3.5})
                                harvested.append({"fen": cur_fen, "boost_cliff": 60, "weight": 2.0})
                            elif abs(cur_white_cp) <= 300 and rng.random() < 0.25:
                                harvested.append({"fen": cur_fen, "boost_cliff": 0, "weight": 2.0})
                        prev_white_cp = cur_white_cp
                        prev_fen = cur_fen
                else:
                    prev_fen = None
                    prev_white_cp = None
                node = next_node
    finally:
        sf.close()
    return harvested


def _split_pgn_games(pgn_paths: list[str]) -> list[tuple[str, str]]:
    games: list[tuple[str, str]] = []
    for p in pgn_paths:
        text = Path(p).read_text(encoding="utf-8", errors="ignore")
        # Split on Event header cleanly
        chunks = text.split("\n[Event ")
        for idx, ch in enumerate(chunks):
            if not ch.strip():
                continue
            pgn_str = ch if idx == 0 else "[Event " + ch
            games.append((pgn_str, p))
    return games


def harvest_and_relabel(
    *,
    pgn_paths: list[str],
    out_dir: str | Path,
    sf_bin: str,
    catfish_prefix: str = "catfish",
    workers: int = 14,
    scan_nodes: int = 2500,
    deep_nodes: int = 12_000,
    shallow_nodes: int = 400,
    prefix: str = "adv",
) -> dict[str, object]:
    games = _split_pgn_games(pgn_paths)
    if not games:
        return {"games": 0, "harvested": 0}

    chunk_size = max(1, (len(games) + workers - 1) // workers)
    tasks = [(games[i : i + chunk_size], catfish_prefix, sf_bin, scan_nodes) for i in range(0, len(games), chunk_size)]

    seen_fens: dict[str, dict] = {}
    with mp.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(_scan_game_chunk, tasks):
            for rec in res:
                fen = rec["fen"]
                old = seen_fens.get(fen)
                if old is None or rec["weight"] > old["weight"]:
                    seen_fens[fen] = rec

    fens_path = Path(out_dir) / f"{prefix}_candidates.jsonl"
    fens_path.parent.mkdir(parents=True, exist_ok=True)
    with fens_path.open("w", encoding="utf-8") as f:
        for rec in seen_fens.values():
            f.write(json.dumps(rec) + "\n")

    rel_stats = relabel_fens(
        fens_jsonl=fens_path,
        out_dir=out_dir,
        sf_bin=sf_bin,
        workers=workers,
        deep_nodes=deep_nodes,
        shallow_nodes=shallow_nodes,
        prefix=prefix,
    )
    return {"games": len(games), "unique_candidates": len(seen_fens), **rel_stats}


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest adversarial collapses/blunders from sparring PGNs")
    parser.add_argument("--pgns", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sf-bin", required=True)
    parser.add_argument("--catfish-prefix", default="catfish")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--prefix", default="adv")
    args = parser.parse_args()
    res = harvest_and_relabel(
        pgn_paths=args.pgns,
        out_dir=args.out_dir,
        sf_bin=args.sf_bin,
        catfish_prefix=args.catfish_prefix,
        workers=args.workers,
        prefix=args.prefix,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
