"""Streamed dataset mining from Lichess Open Database without retaining bulky raw archives."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing as mp
import random
import re
import shlex
import subprocess
import urllib.request
from pathlib import Path

import chess
import chess.pgn

from catfish_train.dataset import ShardWriter, is_standard_legal_board, pack_board_to_occ_nibbles

EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
STANDARD_LIST_URL = "https://database.lichess.org/standard/list.txt"

EVAL_TAG_RE = re.compile(r"\[%eval\s+([#+-]?[\d.]+)\]")


def _cp_to_wdl(cp: int, n_pieces: int) -> tuple[float, float, float]:
    """Convert centipawn score (STM perspective) to calibrated (p_win, p_draw, p_loss)."""
    x = max(-12.0, min(12.0, cp / 400.0))
    expected = 1.0 / (1.0 + math.exp(-x))
    # Draw rate peaks around equal positions & endgame, shrinks in decisive positions
    balance = max(0.0, 1.0 - abs(expected - 0.5) * 2.0)
    phase_draw = 0.28 + 0.20 * (1.0 - min(32, n_pieces) / 32.0)
    p_draw = min(2.0 * expected, 2.0 * (1.0 - expected), phase_draw * (balance ** 1.3))
    p_win = max(0.0, expected - 0.5 * p_draw)
    p_loss = max(0.0, 1.0 - p_win - p_draw)
    s = p_win + p_draw + p_loss
    return (p_win / s, p_draw / s, p_loss / s)


def _score_from_eval_obj(pv_entry: dict, turn: chess.Color) -> int | None:
    """Return centipawn score from side-to-move perspective (eval db scores are White-perspective)."""
    if "cp" in pv_entry:
        sc = int(pv_entry["cp"])
    elif "mate" in pv_entry:
        m = int(pv_entry["mate"])
        sc = 2000 if m > 0 else -2000
    else:
        return None
    return sc if turn == chess.WHITE else -sc


def mine_eval_stream(
    *,
    out_dir: str | Path,
    max_positions: int = 8_000_000,
    min_depth: int = 18,
    sample_fens_out: str | Path | None = None,
    sample_fens_limit: int = 250_000,
    url: str = EVAL_URL,
) -> dict[str, int]:
    """Stream lichess_db_eval.jsonl.zst directly into compact shards without storing raw JSONL."""
    writer = ShardWriter(out_dir, prefix="eval", max_rows=1_500_000)
    rng = random.Random(42)
    sampled_fens: list[dict[str, object]] = []
    seen = 0
    kept = 0

    cmd = f"curl -sL {shlex.quote(url)} | zstd -dc"
    proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024)
    assert proc.stdout is not None

    try:
        for line in proc.stdout:
            if not line.strip():
                continue
            seen += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            evals = rec.get("evals")
            if not evals:
                continue
            best_ev = max(evals, key=lambda e: e.get("depth", 0))
            depth = int(best_ev.get("depth", 0))
            if depth < min_depth:
                continue
            pvs = best_ev.get("pvs") or []
            if not pvs:
                continue

            fen = rec.get("fen", "")
            try:
                board = chess.Board(fen)
            except ValueError:
                continue
            if not is_standard_legal_board(board) or board.is_game_over() or board.is_check():
                continue

            cp1 = _score_from_eval_obj(pvs[0], board.turn)
            if cp1 is None or abs(cp1) > 2500:
                continue

            # Require strictly quiet best move so NNUE learns clean quiet static eval (not post-capture)
            q_from, q_to = -1, -1
            line_moves = (pvs[0].get("line") or "").split()
            if line_moves:
                try:
                    mv = chess.Move.from_uci(line_moves[0])
                    if mv in board.legal_moves and not board.is_capture(mv) and mv.promotion is None:
                        q_from = mv.from_square
                        q_to = mv.to_square
                except ValueError:
                    pass
            if q_from < 0:
                continue

            n_pieces = len(board.piece_map())
            # Keep winning endgames (<= 12 pieces) unsampled so mate/winning endgame buckets learn cleanly
            if abs(cp1) > 1500 and n_pieces > 12 and rng.random() > 0.35:
                continue

            if "mate" in pvs[0]:
                wdl = (0.995, 0.003, 0.002) if cp1 > 0 else (0.002, 0.003, 0.995)
            else:
                wdl = _cp_to_wdl(cp1, n_pieces)

            sigma_cliff = -1
            if len(pvs) >= 2:
                cp2 = _score_from_eval_obj(pvs[1], board.turn)
                if cp2 is not None:
                    gap = max(0, cp1 - cp2)
                    sigma_cliff = max(0, min(600, int(round(gap * 0.75))))

            writer.add(
                board,
                wdl=wdl,
                v_true_cp=max(-2500, min(2500, cp1)),
                sigma_cliff=sigma_cliff,
                delta_mirage=32767,
                quiet_from=q_from,
                quiet_to=q_to,
                weight=1.0,
            )
            kept += 1

            # Reservoir-sample diverse middlegame FENs for full 5-head Stockfish relabeling
            if sample_fens_out and n_pieces >= 12 and abs(cp1) <= 500:
                item = {"fen": board.fen(), "boost_cliff": 0, "weight": 1.5}
                if len(sampled_fens) < sample_fens_limit:
                    sampled_fens.append(item)
                else:
                    j = rng.randint(0, kept - 1)
                    if j < sample_fens_limit:
                        sampled_fens[j] = item

            if kept >= max_positions:
                break
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        writer.flush()

    if sample_fens_out:
        out_p = Path(sample_fens_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for item in sampled_fens:
                f.write(json.dumps(item) + "\n")

    return {"seen": seen, "kept": kept, "sampled_for_relabel": len(sampled_fens)}


def mine_puzzles(
    *,
    out_fens: str | Path,
    max_puzzles: int = 120_000,
    min_rating: int = 1800,
    url: str = PUZZLE_URL,
) -> dict[str, int]:
    """Stream lichess_db_puzzle.csv.zst and extract sharp tactical middlegame positions."""
    cmd = f"curl -sL {shlex.quote(url)} | zstd -dc"
    proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024)
    assert proc.stdout is not None

    out_p = Path(out_fens)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    seen = 0
    rng = random.Random(101)

    try:
        reader = csv.DictReader(proc.stdout)
        with out_p.open("w", encoding="utf-8") as fout:
            for row in reader:
                seen += 1
                try:
                    rating = int(row.get("Rating", "0"))
                except ValueError:
                    continue
                if rating < min_rating:
                    continue
                fen = row.get("FEN", "")
                moves = (row.get("Moves") or "").split()
                if not fen or len(moves) < 2:
                    continue
                try:
                    board = chess.Board(fen)
                    # Puzzle FEN is right before opponent blunder; push opponent's blunder move
                    blunder_mv = chess.Move.from_uci(moves[0])
                    if blunder_mv not in board.legal_moves:
                        continue
                    # Capture BOTH pre-blunder defensive cliff & post-blunder tactical position
                    if len(board.piece_map()) >= 10:
                        if rng.random() < 0.5:
                            fout.write(json.dumps({"fen": board.fen(), "boost_cliff": 140, "weight": 2.0}) + "\n")
                            kept += 1
                        board.push(blunder_mv)
                        fout.write(json.dumps({"fen": board.fen(), "boost_cliff": 100, "weight": 2.0}) + "\n")
                        kept += 1
                except ValueError:
                    continue
                if kept >= max_puzzles:
                    break
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)

    return {"seen": seen, "kept": kept}


def _latest_standard_pgn_url() -> str:
    with urllib.request.urlopen(STANDARD_LIST_URL, timeout=15) as resp:
        urls = [ln.strip() for ln in resp.read().decode("utf-8").splitlines() if ln.strip().endswith(".pgn.zst")]
    if not urls:
        raise RuntimeError("No PGN URLs found at Lichess standard list.txt")
    # Pick second-newest or newest compact monthly file (usually newest is at top)
    return urls[0]


def _parse_pgn_eval_cp(comment: str) -> int | None:
    m = EVAL_TAG_RE.search(comment)
    if not m:
        return None
    tok = m.group(1)
    if tok.startswith("#"):
        return 2500 if not tok.startswith("#-") else -2500
    try:
        return int(round(float(tok) * 100.0))
    except ValueError:
        return None


def _iter_raw_pgn_games(stream):
    """Yield raw PGN text blocks separated by '[Event ' headers."""
    lines: list[str] = []
    for line in stream:
        if line.startswith("[Event ") and lines:
            yield "".join(lines)
            lines = [line]
        else:
            lines.append(line)
    if lines:
        yield "".join(lines)


def _passes_blitz_prefilter(raw_game: str, min_elo: int, max_elo: int, rng: random.Random) -> bool:
    """Fast line scan before expensive python-chess PGN parsing."""
    blank_idx = raw_game.find("\n\n")
    if blank_idx < 0:
        return False
    headers = raw_game[:blank_idx]
    movetext = raw_game[blank_idx + 2 :]
    if "[Variant " in headers and '[Variant "Standard"]' not in headers:
        return False

    tc_m = re.search(r'\[TimeControl "(\d+)\+\d+"\]', headers)
    w_m = re.search(r'\[WhiteElo "(\d+)"\]', headers)
    b_m = re.search(r'\[BlackElo "(\d+)"\]', headers)
    if not (tc_m and w_m and b_m):
        return False
    base_s = int(tc_m.group(1))
    if base_s < 120 or base_s > 480:
        return False
    w_elo = int(w_m.group(1))
    b_elo = int(b_m.group(1))
    if min(w_elo, b_elo) < min_elo or max(w_elo, b_elo) > max_elo:
        return False
    if "[%eval " in movetext:
        return True
    return rng.random() < 0.02


def mine_blitz_blunders(
    *,
    out_fens: str | Path,
    max_positions: int = 180_000,
    min_elo: int = 2300,
    max_elo: int = 2750,
    pgn_url: str | None = None,
) -> dict[str, int]:
    """Stream a Lichess standard PGN.zst and mine 2300-2750 blitz middlegame blunder positions."""
    url = pgn_url or _latest_standard_pgn_url()
    cmd = f"curl -sL {shlex.quote(url)} | zstd -dc"
    proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024)
    assert proc.stdout is not None

    out_p = Path(out_fens)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    games_seen = 0
    blitz_games = 0
    kept = 0
    rng = random.Random(2026)

    try:
        with out_p.open("w", encoding="utf-8") as fout:
            for raw_game in _iter_raw_pgn_games(proc.stdout):
                if kept >= max_positions:
                    break
                games_seen += 1
                if not _passes_blitz_prefilter(raw_game, min_elo, max_elo, rng):
                    continue
                game = chess.pgn.read_game(io.StringIO(raw_game))
                if game is None:
                    continue

                blitz_games += 1
                node = game
                prev_white_cp: int | None = None
                ply = 0
                while node.variations and kept < max_positions:
                    next_node = node.variation(0)
                    board = node.board()
                    ply += 1
                    cur_white_cp = _parse_pgn_eval_cp(next_node.comment or "")
                    n_pieces = len(board.piece_map())
                    if 14 <= ply <= 76 and n_pieces >= 12:
                        if prev_white_cp is not None and cur_white_cp is not None:
                            # Eval drop from mover's perspective (next_node moved from board.turn)
                            drop = (prev_white_cp - cur_white_cp) if board.turn == chess.WHITE else (cur_white_cp - prev_white_cp)
                            if drop >= 120 and abs(prev_white_cp) <= 500:
                                fout.write(
                                    json.dumps({"fen": board.fen(), "boost_cliff": 200, "weight": 3.0}) + "\n"
                                )
                                kept += 1
                            elif abs(cur_white_cp) <= 350 and rng.random() < 0.08:
                                fout.write(
                                    json.dumps({"fen": board.fen(), "boost_cliff": 0, "weight": 1.5}) + "\n"
                                )
                                kept += 1
                        elif rng.random() < 0.05:
                            fout.write(json.dumps({"fen": board.fen(), "boost_cliff": 0, "weight": 1.5}) + "\n")
                            kept += 1
                    prev_white_cp = cur_white_cp
                    node = next_node
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)

    return {"games_seen": games_seen, "blitz_games": blitz_games, "kept": kept, "url": url}


def _passes_eval_pgn_prefilter(raw_game: str, min_elo: int) -> bool:
    """Fast line scan keeping Standard Lichess games with embedded [%eval] annotations."""
    blank_idx = raw_game.find("\n\n")
    if blank_idx < 0:
        return False
    headers = raw_game[:blank_idx]
    movetext = raw_game[blank_idx + 2 :]
    if "[Variant " in headers and '[Variant "Standard"]' not in headers:
        return False
    if "[%eval " not in movetext:
        return False
    w_m = re.search(r'\[WhiteElo "(\d+)"\]', headers)
    b_m = re.search(r'\[BlackElo "(\d+)"\]', headers)
    if not (w_m and b_m):
        return False
    return min(int(w_m.group(1)), int(b_m.group(1))) >= min_elo


def _extract_pgn_quiet_worker(item: tuple[str, int]) -> list[tuple[int, bytes, int, tuple[float, float, float], int, int, int]]:
    """Parse one raw PGN game and return packed quiet eval rows."""
    raw_game, seed = item
    game = chess.pgn.read_game(io.StringIO(raw_game))
    if game is None:
        return []
    rng = random.Random(seed)
    rows: list[tuple[int, bytes, int, tuple[float, float, float], int, int, int]] = []
    node = game
    prev_white_cp: int | None = None
    ply = 0
    mg_kept = 0
    eg_kept = 0
    while node.variations:
        next_node = node.variation(0)
        cur_white_cp = _parse_pgn_eval_cp(next_node.comment or "")
        board = node.board()
        if ply >= 8 and prev_white_cp is not None and cur_white_cp is not None:
            mv = next_node.move
            if abs(prev_white_cp) < 2000 and abs(cur_white_cp) < 2000:
                eval_stable = abs(prev_white_cp - cur_white_cp) <= 60
            else:
                eval_stable = (prev_white_cp > 0 and cur_white_cp > 0) or (
                    prev_white_cp < 0 and cur_white_cp < 0
                )
            if eval_stable and not board.is_check() and not board.is_capture(mv) and mv.promotion is None:
                n_pieces = len(board.piece_map())
                is_endgame = n_pieces <= 12
                allow = (is_endgame and eg_kept < 8 and rng.random() < 0.50) or (
                    not is_endgame and mg_kept < 12 and rng.random() < 0.30
                )
                if allow and is_standard_legal_board(board):
                    cp_stm = prev_white_cp if board.turn == chess.WHITE else -prev_white_cp
                    cp_stm = max(-2500, min(2500, cp_stm))
                    if abs(cp_stm) >= 2000:
                        wdl = (0.995, 0.003, 0.002) if cp_stm > 0 else (0.002, 0.003, 0.995)
                    else:
                        wdl = _cp_to_wdl(cp_stm, n_pieces)
                    occ, nib, stm = pack_board_to_occ_nibbles(board)
                    rows.append((occ, nib, stm, wdl, cp_stm, mv.from_square, mv.to_square))
                    if is_endgame:
                        eg_kept += 1
                    else:
                        mg_kept += 1
        prev_white_cp = cur_white_cp
        node = next_node
        ply += 1
    return rows


def mine_pgn_quiet_eval(
    *,
    out_dir: str | Path,
    max_positions: int = 5_000_000,
    min_elo: int = 1600,
    pgn_url: str | None = None,
    workers: int = 12,
) -> dict[str, object]:
    """Stream Lichess annotated PGN games and shard independent quiet positions with uniform 2026 SF evals."""
    url = pgn_url or _latest_standard_pgn_url()
    cmd = f"curl -sL {shlex.quote(url)} | zstd -dc"
    proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024)
    assert proc.stdout is not None

    writer = ShardWriter(out_dir, prefix="pgn_quiet", max_rows=500_000)
    games_seen = 0
    eval_games = 0
    kept = 0

    def _filtered_items():
        nonlocal games_seen, eval_games
        for raw_game in _iter_raw_pgn_games(proc.stdout):
            games_seen += 1
            if not _passes_eval_pgn_prefilter(raw_game, min_elo):
                continue
            eval_games += 1
            yield (raw_game, 202610 + eval_games)

    try:
        if workers <= 1:
            for item in _filtered_items():
                if kept >= max_positions:
                    break
                for occ, nib, stm, wdl, cp_stm, qf, qt in _extract_pgn_quiet_worker(item):
                    writer.add_packed(occ, nib, stm, wdl=wdl, v_true_cp=cp_stm, quiet_from=qf, quiet_to=qt, weight=1.0)
                    kept += 1
                    if kept >= max_positions:
                        break
        else:
            with mp.Pool(processes=workers) as pool:
                for rows in pool.imap_unordered(_extract_pgn_quiet_worker, _filtered_items(), chunksize=32):
                    for occ, nib, stm, wdl, cp_stm, qf, qt in rows:
                        writer.add_packed(occ, nib, stm, wdl=wdl, v_true_cp=cp_stm, quiet_from=qf, quiet_to=qt, weight=1.0)
                        kept += 1
                        if kept >= max_positions:
                            break
                    if kept >= max_positions:
                        pool.terminate()
                        break
        writer.flush()
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)

    return {
        "games_seen": games_seen,
        "eval_games": eval_games,
        "kept": kept,
        "shards": len(writer.shard_paths),
        "url": url,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream-mine training data from Lichess Open Database")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ev = sub.add_parser("eval-stream")
    p_ev.add_argument("--out-dir", required=True)
    p_ev.add_argument("--max-positions", type=int, default=6_000_000)
    p_ev.add_argument("--min-depth", type=int, default=18)
    p_ev.add_argument("--sample-fens-out", default=None)
    p_ev.add_argument("--sample-fens-limit", type=int, default=250_000)

    p_pz = sub.add_parser("puzzles")
    p_pz.add_argument("--out-fens", required=True)
    p_pz.add_argument("--max-puzzles", type=int, default=120_000)
    p_pz.add_argument("--min-rating", type=int, default=1800)

    p_pgn = sub.add_parser("pgn-blunders")
    p_pgn.add_argument("--out-fens", required=True)
    p_pgn.add_argument("--max-positions", type=int, default=180_000)
    p_pgn.add_argument("--min-elo", type=int, default=2300)
    p_pgn.add_argument("--max-elo", type=int, default=2750)
    p_pgn.add_argument("--url", default=None)

    p_pq = sub.add_parser("pgn-quiet-eval")
    p_pq.add_argument("--out-dir", required=True)
    p_pq.add_argument("--max-positions", type=int, default=5_000_000)
    p_pq.add_argument("--min-elo", type=int, default=1600)
    p_pq.add_argument("--url", default=None)
    p_pq.add_argument("--workers", type=int, default=12)

    args = parser.parse_args()
    if args.cmd == "eval-stream":
        print(
            json.dumps(
                mine_eval_stream(
                    out_dir=args.out_dir,
                    max_positions=args.max_positions,
                    min_depth=args.min_depth,
                    sample_fens_out=args.sample_fens_out,
                    sample_fens_limit=args.sample_fens_limit,
                )
            )
        )
    elif args.cmd == "puzzles":
        print(
            json.dumps(
                mine_puzzles(out_fens=args.out_fens, max_puzzles=args.max_puzzles, min_rating=args.min_rating)
            )
        )
    elif args.cmd == "pgn-blunders":
        print(
            json.dumps(
                mine_blitz_blunders(
                    out_fens=args.out_fens,
                    max_positions=args.max_positions,
                    min_elo=args.min_elo,
                    max_elo=args.max_elo,
                    pgn_url=args.url,
                )
            )
        )
    elif args.cmd == "pgn-quiet-eval":
        print(
            json.dumps(
                mine_pgn_quiet_eval(
                    out_dir=args.out_dir,
                    max_positions=args.max_positions,
                    min_elo=args.min_elo,
                    pgn_url=args.url,
                    workers=args.workers,
                )
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
