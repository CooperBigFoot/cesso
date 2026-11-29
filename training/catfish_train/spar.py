"""Fastchess sparring gauntlet runner with PGN identity, legality, and Elo statistics."""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

import chess.pgn


def verify_pgn_identities(pgn_text: str, expected_names: set[str]) -> dict[str, object]:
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


def _parse_pgn_results(pgn_text: str, target_name: str) -> dict[str, object]:
    wins = losses = draws = 0
    illegal = 0
    forfeits = 0
    stream = io.StringIO(pgn_text)
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        hdr = game.headers
        term = hdr.get("Termination", "").lower()
        if "illegal" in term:
            illegal += 1
        if "time forfeit" in term:
            forfeits += 1
        res = hdr.get("Result", "*")
        white = hdr.get("White", "")
        black = hdr.get("Black", "")
        if res == "1/2-1/2":
            draws += 1
        elif res == "1-0":
            if white == target_name:
                wins += 1
            elif black == target_name:
                losses += 1
        elif res == "0-1":
            if black == target_name:
                wins += 1
            elif white == target_name:
                losses += 1

    n = wins + losses + draws
    if n == 0:
        return {"games": 0, "w": 0, "l": 0, "d": 0, "score_pct": 0.0, "elo_diff": 0.0, "elo_err95": 0.0, "los_pct": 50.0, "illegal": illegal, "forfeits": forfeits}

    score = (wins + 0.5 * draws) / n
    s_clamp = max(0.005, min(0.995, score))
    elo = -400.0 * math.log10(1.0 / s_clamp - 1.0)
    var = (wins * (1.0 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * (0.0 - score) ** 2) / max(1, n)
    se = math.sqrt(var / max(1, n))
    s_hi = min(0.995, score + 1.96 * se)
    s_lo = max(0.005, score - 1.96 * se)
    elo_hi = -400.0 * math.log10(1.0 / s_hi - 1.0)
    elo_lo = -400.0 * math.log10(1.0 / s_lo - 1.0)
    err95 = 0.5 * (elo_hi - elo_lo)
    z = (score - 0.5) / max(1e-6, se)
    los = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return {
        "games": n,
        "w": wins,
        "l": losses,
        "d": draws,
        "score_pct": round(score * 100.0, 2),
        "elo_diff": round(elo, 2),
        "elo_err95": round(err95, 2),
        "los_pct": round(los, 2),
        "illegal": illegal,
        "forfeits": forfeits,
    }


def _parse_engine_spec(spec: str) -> list[str]:
    """Parse 'name=...,cmd=...,option.K=V,...' into fastchess -engine args."""
    parts = spec.split(",")
    args = ["-engine"]
    for p in parts:
        args.append(p)
    return args


def run_match(
    *,
    fastchess_bin: str,
    engine_a: str,
    engine_b: str,
    name_a: str,
    epd_path: str,
    pgn_out: str,
    rounds: int = 50,
    tc: str = "8+0.08",
    concurrency: int = 12,
    adjudicate: bool = True,
) -> dict[str, object]:
    Path(pgn_out).parent.mkdir(parents=True, exist_ok=True)
    if Path(pgn_out).exists():
        Path(pgn_out).unlink()

    cmd = [
        fastchess_bin,
        *_parse_engine_spec(engine_a),
        *_parse_engine_spec(engine_b),
        "-each", "proto=uci", f"tc={tc}",
        "-openings", f"file={epd_path}", "format=epd", "order=sequential",
        "-repeat",
        "-rounds", str(rounds),
        "-games", "2",
        "-concurrency", str(concurrency),
        "-recover",
    ]
    if adjudicate:
        cmd.extend([
            "-resign", "movecount=5", "score=800", "twosided=true",
            "-draw", "movenumber=45", "movecount=8", "score=15",
        ])
    cmd.extend(["-pgnout", f"file={pgn_out}"])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"fastchess failed ({proc.returncode}): {proc.stderr[-500:]}\n{proc.stdout[-500:]}")

    pgn_text = Path(pgn_out).read_text(encoding="utf-8", errors="ignore")
    # Extract both engine names from specs
    names = set()
    for sp in (engine_a, engine_b):
        for tok in sp.split(","):
            if tok.startswith("name="):
                names.add(tok.split("=", 1)[1])

    ident = verify_pgn_identities(pgn_text, names)
    stats = _parse_pgn_results(pgn_text, name_a)
    return {"identities": ident, "stats": stats, "pgn": pgn_out}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fastchess sparring match and report verified Elo stats")
    parser.add_argument("--fastchess", required=True)
    parser.add_argument("--engine-a", required=True)
    parser.add_argument("--engine-b", required=True)
    parser.add_argument("--name-a", required=True)
    parser.add_argument("--epd", required=True)
    parser.add_argument("--pgn-out", required=True)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--tc", default="8+0.08")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--no-adjudicate", action="store_true")
    args = parser.parse_args()

    res = run_match(
        fastchess_bin=args.fastchess,
        engine_a=args.engine_a,
        engine_b=args.engine_b,
        name_a=args.name_a,
        epd_path=args.epd,
        pgn_out=args.pgn_out,
        rounds=args.rounds,
        tc=args.tc,
        concurrency=args.concurrency,
        adjudicate=not args.no_adjudicate,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
