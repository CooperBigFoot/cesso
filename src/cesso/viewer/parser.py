"""Parsers for fastchess benchmark logs, PGNs, and read-only Hetzner VM snapshots."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from cesso.cloud.hetzner import HetznerClient, ssh_run

_COMMENT_RE = re.compile(
    r"^\s*(?P<score>[+-]?(?:\d+(?:\.\d+)?|M\d+|-M\d+))/(?P<depth>\d+)\s+(?P<time>\d+(?:\.\d+)?)s"
)
_SCORE_LINE_RE = re.compile(
    r"Score of\s+\S+\s+vs\s+\S+:\s+(\d+)\s*-\s*(\d+)\s*-\s*(\d+)\s*\[([0-9.]+)\]\s*(\d+)"
)
_ELO_RE = re.compile(r"\bElo:\s*([+-]?\d+(?:\.\d+)?|nan|-?inf)\s*\+/-\s*(\d+(?:\.\d+)?|nan|-?inf)")
_NELO_RE = re.compile(r"nElo:\s*([+-]?\d+(?:\.\d+)?|nan|-?inf)\s*\+/-\s*(\d+(?:\.\d+)?|nan|-?inf)")
_LOS_RE = re.compile(r"LOS:\s*([0-9.]+)\s*%")
_DRAW_RE = re.compile(r"DrawRatio:\s*([0-9.]+)\s*%")
_GAMES_RE = re.compile(
    r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([0-9.]+)\s*\(([0-9.]+)\s*%\)"
)
_PTNML_RE = re.compile(r"Ptnml\(0-2\):\s*\[([^\]]+)\]")
_TIME_RE = re.compile(r"Total Time:\s*([0-9:]+)")


def _safe_float(val: str) -> float | None:
    try:
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return round(f, 2)
    except ValueError:
        return None


def _last_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def parse_fastchess_log(text: str) -> dict[str, Any]:
    """Extract cumulative match statistics from a fastchess log."""
    stats: dict[str, Any] = {
        "games": 0,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "points": 0.0,
        "score_pct": 0.0,
        "elo": None,
        "elo_error": None,
        "nelo": None,
        "los": None,
        "draw_ratio": None,
        "ptnml": [],
        "total_time": None,
        "finished": False,
    }

    if m := _last_match(_GAMES_RE, text):
        stats["games"] = int(m.group(1))
        stats["wins"] = int(m.group(2))
        stats["losses"] = int(m.group(3))
        stats["draws"] = int(m.group(4))
        stats["points"] = float(m.group(5))
        stats["score_pct"] = float(m.group(6))
    else:
        if last := _last_match(_SCORE_LINE_RE, text):
            w, l_, d = int(last.group(1)), int(last.group(2)), int(last.group(3))
            tot = int(last.group(5))
            stats["wins"] = w
            stats["losses"] = l_
            stats["draws"] = d
            stats["games"] = tot
            stats["points"] = round(w + 0.5 * d, 1)
            stats["score_pct"] = round(float(last.group(4)) * 100.0, 2)

    if m := _last_match(_ELO_RE, text):
        stats["elo"] = _safe_float(m.group(1))
        stats["elo_error"] = _safe_float(m.group(2))
    if m := _last_match(_NELO_RE, text):
        stats["nelo"] = _safe_float(m.group(1))
    if m := _last_match(_LOS_RE, text):
        stats["los"] = _safe_float(m.group(1))
    if m := _last_match(_DRAW_RE, text):
        stats["draw_ratio"] = _safe_float(m.group(1))
    if m := _last_match(_PTNML_RE, text):
        stats["ptnml"] = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
    if m := _last_match(_TIME_RE, text):
        stats["total_time"] = m.group(1)

    stats["finished"] = ("Finished match" in text) or (stats["total_time"] is not None)
    return stats


def _parse_tc(tc_str: str) -> tuple[float, float]:
    if "+" in tc_str:
        base_s, inc_s = tc_str.split("+", 1)
        return float(base_s), float(inc_s)
    try:
        return float(tc_str), 0.0
    except ValueError:
        return 5.0, 0.05


def _parse_comment(comment: str) -> tuple[int | None, int | None, int | None, float | None]:
    """Return (eval_cp, mate_in, depth, move_time_s) from fastchess PGN move comment."""
    m = _COMMENT_RE.match(comment or "")
    if not m:
        return None, None, None, None
    sc_str = m.group("score")
    depth = int(m.group("depth"))
    move_time_s = float(m.group("time"))
    if "M" in sc_str:
        sign = -1 if sc_str.startswith("-") else 1
        mate_val = sign * int(sc_str.replace("+", "").replace("-", "").replace("M", ""))
        return None, mate_val, depth, move_time_s
    cp = int(round(float(sc_str) * 100.0))
    return cp, None, depth, move_time_s


def parse_pgn_games(text: str, max_games: int | None = None) -> list[dict[str, Any]]:
    """Parse fastchess PGN text into structured per-ply timelines with clocks and evals."""
    stream = io.StringIO(text)
    games: list[dict[str, Any]] = []
    idx = 0
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        idx += 1
        headers = game.headers
        tc_str = headers.get("TimeControl", "5+0.05")
        base_s, inc_s = _parse_tc(tc_str)
        wtime_s = base_s
        btime_s = base_s

        board = game.board()
        start_fen = board.fen()
        moves: list[dict[str, Any]] = []

        node = game
        while node.variations:
            nxt = node.variations[0]
            mv = nxt.move
            mover_is_white = board.turn == chess.WHITE
            san = board.san(mv)
            uci = mv.uci()
            board.push(mv)

            eval_cp, mate_in, depth, move_time_s = _parse_comment(nxt.comment)
            if move_time_s is not None:
                if mover_is_white:
                    wtime_s = max(0.0, round(wtime_s - move_time_s + inc_s, 3))
                else:
                    btime_s = max(0.0, round(btime_s - move_time_s + inc_s, 3))

            white_eval_cp: int | None = None
            white_mate: int | None = None
            if eval_cp is not None:
                white_eval_cp = eval_cp if mover_is_white else -eval_cp
            if mate_in is not None:
                white_mate = mate_in if mover_is_white else -mate_in

            moves.append(
                {
                    "ply": len(moves) + 1,
                    "uci": uci,
                    "san": san,
                    "fen": board.fen(),
                    "turn": "w" if mover_is_white else "b",
                    "eval_cp": eval_cp,
                    "white_eval_cp": white_eval_cp,
                    "mate_in": mate_in,
                    "white_mate": white_mate,
                    "depth": depth,
                    "move_time_s": move_time_s,
                    "wtime_s": wtime_s,
                    "btime_s": btime_s,
                }
            )
            node = nxt

        games.append(
            {
                "index": idx,
                "round": headers.get("Round", str(idx)),
                "white": headers.get("White", "White"),
                "black": headers.get("Black", "Black"),
                "result": headers.get("Result", "*"),
                "opening": headers.get("Opening", ""),
                "eco": headers.get("ECO", ""),
                "time_control": tc_str,
                "start_fen": start_fen,
                "ply_count": len(moves),
                "moves": moves,
            }
        )
        if max_games is not None and len(games) >= max_games:
            break
    return games


def list_tournament_runs(benchmarks_dir: Path) -> list[dict[str, Any]]:
    """Return summary metadata for all local benchmark runs under benchmarks_dir."""
    if not benchmarks_dir.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for run_dir in sorted(benchmarks_dir.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        summary_file = run_dir / "summary.json"
        meta: dict[str, Any] = {"run_id": run_dir.name}
        if summary_file.is_file():
            try:
                raw = json.loads(summary_file.read_text(encoding="utf-8"))
                meta["tc"] = raw.get("tc")
                meta["server"] = raw.get("server")
                meta["profiles"] = raw.get("profiles")
            except Exception:
                pass
        meta["match_files"] = sorted(p.stem for p in run_dir.glob("*.pgn"))
        runs.append(meta)
    return runs


def _resolve_within(base_dir: Path, *parts: str) -> Path:
    base = base_dir.resolve()
    target = (base.joinpath(*parts)).resolve()
    if not target.is_relative_to(base):
        raise FileNotFoundError("Invalid tournament path")
    return target


def load_tournament_run(benchmarks_dir: Path, run_id: str) -> dict[str, Any]:
    """Load all match logs and PGN metadata (and optionally parsed games) for a run."""
    run_dir = _resolve_within(benchmarks_dir, run_id)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Benchmark run '{run_id}' not found")

    nps_text = ""
    nps_file = run_dir / "nps_bench.txt"
    if nps_file.is_file():
        nps_text = nps_file.read_text(encoding="utf-8").strip()

    summary_meta: dict[str, Any] = {}
    summary_file = run_dir / "summary.json"
    if summary_file.is_file():
        summary_meta = json.loads(summary_file.read_text(encoding="utf-8"))

    matches: list[dict[str, Any]] = []
    log_files = sorted(p for p in run_dir.glob("*.log") if p.name != "docker_build.log")
    for log_path in log_files:
        name = log_path.stem
        stats = parse_fastchess_log(log_path.read_text(encoding="utf-8", errors="ignore"))
        pgn_path = run_dir / f"{name}.pgn"
        games_summary: list[dict[str, Any]] = []
        if pgn_path.is_file():
            parsed = parse_pgn_games(pgn_path.read_text(encoding="utf-8", errors="ignore"))
            for g in parsed:
                games_summary.append(
                    {
                        "index": g["index"],
                        "round": g["round"],
                        "white": g["white"],
                        "black": g["black"],
                        "result": g["result"],
                        "opening": g["opening"],
                        "eco": g["eco"],
                        "ply_count": g["ply_count"],
                    }
                )
        matches.append(
            {
                "name": name,
                "stats": stats,
                "games": games_summary,
            }
        )

    return {
        "run_id": run_id,
        "nps_bench": nps_text,
        "meta": summary_meta,
        "matches": matches,
    }


def load_tournament_game(benchmarks_dir: Path, run_id: str, match_name: str, game_index: int) -> dict[str, Any]:
    """Load one full parsed game timeline from a saved benchmark PGN."""
    pgn_path = _resolve_within(benchmarks_dir, run_id, f"{match_name}.pgn")
    if not pgn_path.is_file():
        raise FileNotFoundError(f"PGN '{match_name}' not found in run '{run_id}'")
    games = parse_pgn_games(pgn_path.read_text(encoding="utf-8", errors="ignore"))
    for g in games:
        if g["index"] == game_index:
            return g
    raise FileNotFoundError(f"Game #{game_index} not found in '{match_name}'")


_VM_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def fetch_hetzner_live_snapshot(ttl_seconds: float = 4.0) -> dict[str, Any]:
    """Read-only snapshot of any active benchmark VM's logs & latest PGN game (cached)."""
    now = time.monotonic()
    if _VM_CACHE["data"] is not None and (now - _VM_CACHE["ts"]) < ttl_seconds:
        return _VM_CACHE["data"]

    try:
        vms = HetznerClient().list_managed_servers(role="benchmark")
    except Exception as exc:
        return {"active": False, "error": str(exc), "matches": []}

    if not vms:
        payload = {"active": False, "matches": []}
        _VM_CACHE["ts"] = now
        _VM_CACHE["data"] = payload
        return payload

    vm = vms[0]
    ip = (vm.get("public_net") or {}).get("ipv4", {}).get("ip")
    if not ip:
        return {"active": False, "matches": []}

    script = (
        "python3 -c '\n"
        "import glob, json, os\n"
        "res = {\"nps\": \"\", \"logs\": {}, \"latest_pgn_name\": \"\", \"latest_pgn_tail\": \"\"}\n"
        "if os.path.exists(\"/root/results/nps_bench.txt\"):\n"
        "    res[\"nps\"] = open(\"/root/results/nps_bench.txt\").read().strip()\n"
        "for p in sorted(glob.glob(\"/root/results/*.log\")):\n"
        "    if p.endswith(\"docker_build.log\"): continue\n"
        "    name = os.path.basename(p)[:-4]\n"
        "    res[\"logs\"][name] = open(p, errors=\"ignore\").read()[-4000:]\n"
        "pgns = sorted(glob.glob(\"/root/results/*.pgn\"), key=os.path.getmtime, reverse=True)\n"
        "if pgns:\n"
        "    res[\"latest_pgn_name\"] = os.path.basename(pgns[0])[:-4]\n"
        "    txt = open(pgns[0], errors=\"ignore\").read()\n"
        "    parts = txt.split(\"[Event \")\n"
        "    if len(parts) > 1:\n"
        "        res[\"latest_pgn_tail\"] = \"[Event \" + parts[-1]\n"
        "print(json.dumps(res))\n"
        "'"
    )
    try:
        proc = ssh_run(ip, script, check=True)
        remote = json.loads(proc.stdout)
        matches = [
            {"name": name, "stats": parse_fastchess_log(txt)}
            for name, txt in remote.get("logs", {}).items()
        ]
        latest_games = parse_pgn_games(remote.get("latest_pgn_tail", ""), max_games=1)
        payload = {
            "active": True,
            "server": {"name": vm.get("name"), "ip": ip, "status": vm.get("status")},
            "nps_bench": remote.get("nps", ""),
            "matches": matches,
            "latest_match": remote.get("latest_pgn_name", ""),
            "latest_game": latest_games[-1] if latest_games else None,
        }
    except Exception as exc:
        payload = {"active": True, "server": {"name": vm.get("name"), "ip": ip}, "error": str(exc), "matches": []}

    _VM_CACHE["ts"] = now
    _VM_CACHE["data"] = payload
    return payload
