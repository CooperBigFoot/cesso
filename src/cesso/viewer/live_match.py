"""Standalone local personality arena streaming real-time thinking, PV, evals, and clocks."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import chess

from cesso.engine.profiles import PROFILES
from cesso.engine.search import Engine

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OPENINGS_PATH = REPO_ROOT / "openings" / "benchmark_suite.epd"


def _pv_to_san(board: chess.Board, pv_uci: list[str]) -> list[str]:
    b = board.copy(stack=False)
    sans: list[str] = []
    for u in pv_uci[:10]:
        try:
            mv = chess.Move.from_uci(u)
            if mv not in b.legal_moves:
                break
            sans.append(b.san(mv))
            b.push(mv)
        except ValueError:
            break
    return sans


class LiveArena:
    """Runs isolated local engine-vs-engine matches without interfering with cloud benchmarks."""

    def __init__(self, openings_path: Path = DEFAULT_OPENINGS_PATH) -> None:
        self.openings_path = openings_path
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = self._empty_state()

    def _empty_state(self) -> dict[str, Any]:
        return {
            "running": False,
            "white_profile": "vanguard-v2",
            "black_profile": "classic",
            "p1_profile": "vanguard-v2",
            "p2_profile": "classic",
            "base_seconds": 10.0,
            "inc_seconds": 0.1,
            "game_num": 0,
            "total_games": 0,
            "opening": "Standard",
            "start_fen": chess.STARTING_FEN,
            "fen": chess.STARTING_FEN,
            "turn": "w",
            "wtime_s": 10.0,
            "btime_s": 10.0,
            "moves": [],
            "thinking": {
                "side": "w",
                "profile": "vanguard-v2",
                "depth": 0,
                "seldepth": 0,
                "nodes": 0,
                "nps": 0,
                "eval_cp": 0,
                "white_eval_cp": 0,
                "mate_in": None,
                "pv_uci": [],
                "pv_san": [],
            },
            "stats": {
                "games": 0,
                "p1_wins": 0,
                "p2_wins": 0,
                "draws": 0,
                "p1_score_pct": 0.0,
                "elo_diff": None,
            },
            "recent_games": [],
            "profiles": sorted(k for k in PROFILES if k != "default"),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def stop(self) -> None:
        self._stop_event.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        with self._lock:
            self._state["running"] = False

    def start(
        self,
        *,
        p1_profile: str = "vanguard-v2",
        p2_profile: str = "classic",
        base_seconds: float = 10.0,
        inc_seconds: float = 0.1,
        rounds: int = 10,
        threads: int = 1,
    ) -> dict[str, Any]:
        self.stop()
        self._stop_event.clear()

        openings = [chess.STARTING_FEN]
        if self.openings_path.is_file():
            lines = [ln.strip() for ln in self.openings_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                openings = lines

        with self._lock:
            self._state = self._empty_state()
            self._state["running"] = True
            self._state["p1_profile"] = p1_profile
            self._state["p2_profile"] = p2_profile
            self._state["base_seconds"] = float(base_seconds)
            self._state["inc_seconds"] = float(inc_seconds)
            self._state["total_games"] = int(rounds) * 2

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(openings, p1_profile, p2_profile, float(base_seconds), float(inc_seconds), int(rounds), int(threads)),
            daemon=True,
        )
        self._thread.start()
        return self.snapshot()

    def _run_loop(
        self,
        openings: list[str],
        p1_profile: str,
        p2_profile: str,
        base_s: float,
        inc_s: float,
        rounds: int,
        threads: int,
    ) -> None:
        eng1 = Engine(hash_mb=32, threads=threads, profile=p1_profile, move_overhead_ms=30)
        eng2 = Engine(hash_mb=32, threads=threads, profile=p2_profile, move_overhead_ms=30)

        p1_w = 0
        p2_w = 0
        draws = 0
        game_idx = 0

        try:
            for r in range(rounds):
                fen = openings[r % len(openings)]
                for color_swap in (False, True):
                    if self._stop_event.is_set():
                        return
                    game_idx += 1
                    w_eng, b_eng = (eng2, eng1) if color_swap else (eng1, eng2)
                    w_prof, b_prof = (p2_profile, p1_profile) if color_swap else (p1_profile, p2_profile)
                    w_eng.clear_hash()
                    b_eng.clear_hash()

                    board = chess.Board(fen)
                    w_ms = int(base_s * 1000)
                    b_ms = int(base_s * 1000)
                    inc_ms = int(inc_s * 1000)
                    moves_log: list[dict[str, Any]] = []

                    with self._lock:
                        self._state["game_num"] = game_idx
                        self._state["white_profile"] = w_prof
                        self._state["black_profile"] = b_prof
                        self._state["start_fen"] = fen
                        self._state["fen"] = fen
                        self._state["turn"] = "w" if board.turn == chess.WHITE else "b"
                        self._state["wtime_s"] = round(w_ms / 1000.0, 2)
                        self._state["btime_s"] = round(b_ms / 1000.0, 2)
                        self._state["moves"] = []

                    while not board.is_game_over(claim_draw=True) and not self._stop_event.is_set():
                        mover_is_w = board.turn == chess.WHITE
                        active_eng = w_eng if mover_is_w else b_eng
                        active_prof = w_prof if mover_is_w else b_prof
                        active_eng.set_fen(board.fen())

                        def on_info(info: dict, _board=board, _is_w=mover_is_w, _prof=active_prof) -> None:
                            cp = info.get("score_cp")
                            mate = info.get("mate_in")
                            w_cp = (cp if _is_w else -cp) if cp is not None else None
                            w_mate = (mate if _is_w else -mate) if mate is not None else None
                            pv_u = info.get("pv", [])
                            with self._lock:
                                self._state["thinking"] = {
                                    "side": "w" if _is_w else "b",
                                    "profile": _prof,
                                    "depth": info.get("depth", 0),
                                    "seldepth": info.get("seldepth", 0),
                                    "nodes": info.get("nodes", 0),
                                    "nps": info.get("nps", 0),
                                    "eval_cp": cp,
                                    "white_eval_cp": w_cp,
                                    "mate_in": mate,
                                    "white_mate": w_mate,
                                    "pv_uci": pv_u,
                                    "pv_san": _pv_to_san(_board, pv_u),
                                }

                        t0 = time.monotonic()
                        res = active_eng.search(
                            wtime_ms=max(20, w_ms),
                            btime_ms=max(20, b_ms),
                            winc_ms=inc_ms,
                            binc_ms=inc_ms,
                            info_cb=on_info,
                            stop_event=self._stop_event,
                        )
                        if self._stop_event.is_set():
                            break
                        elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
                        if mover_is_w:
                            w_ms = max(0, w_ms - elapsed_ms + inc_ms)
                        else:
                            b_ms = max(0, b_ms - elapsed_ms + inc_ms)

                        mv_uci = res["bestmove"]
                        if mv_uci == "0000":
                            break
                        mv = chess.Move.from_uci(mv_uci)
                        san = board.san(mv)
                        pv_san = _pv_to_san(board, res.get("pv", []))
                        board.push(mv)

                        cp = res.get("score_cp")
                        mate = res.get("mate_in")
                        w_cp = (cp if mover_is_w else -cp) if cp is not None else None
                        w_mate = (mate if mover_is_w else -mate) if mate is not None else None

                        moves_log.append(
                            {
                                "ply": len(moves_log) + 1,
                                "uci": mv_uci,
                                "san": san,
                                "fen": board.fen(),
                                "turn": "w" if mover_is_w else "b",
                                "eval_cp": cp,
                                "white_eval_cp": w_cp,
                                "mate_in": mate,
                                "white_mate": w_mate,
                                "depth": res.get("depth", 1),
                                "move_time_s": round(elapsed_ms / 1000.0, 3),
                                "wtime_s": round(w_ms / 1000.0, 2),
                                "btime_s": round(b_ms / 1000.0, 2),
                                "pv_san": pv_san,
                                "pv_uci": res.get("pv", []),
                            }
                        )
                        with self._lock:
                            self._state["fen"] = board.fen()
                            self._state["turn"] = "w" if board.turn == chess.WHITE else "b"
                            self._state["wtime_s"] = round(w_ms / 1000.0, 2)
                            self._state["btime_s"] = round(b_ms / 1000.0, 2)
                            self._state["moves"] = list(moves_log)

                    if self._stop_event.is_set():
                        return

                    outcome = board.outcome(claim_draw=True)
                    result_str = outcome.result() if outcome else "1/2-1/2"
                    if result_str == "1-0":
                        if not color_swap:
                            p1_w += 1
                        else:
                            p2_w += 1
                    elif result_str == "0-1":
                        if not color_swap:
                            p2_w += 1
                        else:
                            p1_w += 1
                    else:
                        draws += 1

                    tot = p1_w + p2_w + draws
                    score = (p1_w + 0.5 * draws) / max(1, tot)
                    elo_diff = None
                    if 0.0 < score < 1.0:
                        elo_diff = round(-400.0 * math.log10(1.0 / score - 1.0), 1)

                    with self._lock:
                        self._state["stats"] = {
                            "games": tot,
                            "p1_wins": p1_w,
                            "p2_wins": p2_w,
                            "draws": draws,
                            "p1_score_pct": round(score * 100.0, 2),
                            "elo_diff": elo_diff,
                        }
                        rec = list(self._state["recent_games"])
                        rec.insert(
                            0,
                            {
                                "game_num": game_idx,
                                "white": w_prof,
                                "black": b_prof,
                                "result": result_str,
                                "plies": len(moves_log),
                            },
                        )
                        self._state["recent_games"] = rec[:25]
        finally:
            with self._lock:
                self._state["running"] = False
