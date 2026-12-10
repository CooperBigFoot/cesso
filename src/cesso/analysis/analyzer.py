"""Vanguard (`vanguard-v2`) Top-3 MultiPV analyzer built over cesso.engine.search."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import chess

from cesso.engine.search import Engine

VANGUARD_PROFILE = "vanguard-v2"
MAX_PV_LEN = 12


@dataclass
class _CandidateLine:
    uci: str
    root_stm_cp: int | None
    root_stm_mate: int | None
    depth: int
    pv_uci: list[str]


def _move_strength_key(line: _CandidateLine) -> tuple[int, int]:
    if line.root_stm_mate is not None:
        if line.root_stm_mate > 0:
            return (2, -line.root_stm_mate)
        return (0, -line.root_stm_mate)
    return (1, line.root_stm_cp if line.root_stm_cp is not None else 0)


def _child_to_root_stm(child_cp: int | None, child_mate: int | None) -> tuple[int | None, int | None]:
    if child_mate is not None:
        if child_mate > 0:
            return None, -child_mate
        if child_mate < 0:
            return None, (-child_mate) + 1
        return None, 1
    if child_cp is None:
        return 0, None
    return -child_cp, None


def _stm_to_white(
    turn: chess.Color,
    stm_cp: int | None,
    stm_mate: int | None,
) -> tuple[int | None, int | None]:
    if turn == chess.WHITE:
        return stm_cp, stm_mate
    return (
        None if stm_cp is None else -stm_cp,
        None if stm_mate is None else -stm_mate,
    )


def _pv_to_san(board: chess.Board, pv_uci: list[str], max_len: int = MAX_PV_LEN) -> tuple[list[str], list[str]]:
    replay = board.copy()
    clean_uci: list[str] = []
    clean_san: list[str] = []
    for uci in pv_uci[:max_len]:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            break
        if move not in replay.legal_moves:
            break
        clean_san.append(replay.san(move))
        clean_uci.append(uci)
        replay.push(move)
    return clean_uci, clean_san


class VanguardAnalyzer:
    """Evaluates positions with Vanguard (`vanguard-v2`) and returns Top-3 legal lines."""

    def __init__(self, hash_mb: int = 64, threads: int = 1) -> None:
        self.hash_mb = max(1, int(hash_mb))
        self.threads = max(1, int(threads))
        self.profile = VANGUARD_PROFILE
        self._engine = Engine(hash_mb=self.hash_mb, threads=self.threads, profile=VANGUARD_PROFILE)

    def request_stop(self) -> None:
        """Interrupt any in-progress Cython search immediately."""
        self._engine.request_stop()

    def _is_stopped(self, stop_event: threading.Event | None) -> bool:
        return stop_event is not None and stop_event.is_set()

    def _evaluate_child_move(
        self,
        board: chess.Board,
        move: chess.Move,
        depth: int,
        movetime_ms: int,
        stop_event: threading.Event | None,
    ) -> tuple[_CandidateLine, int]:
        child = board.copy()
        child.push(move)
        uci = move.uci()

        if child.is_checkmate():
            return _CandidateLine(uci=uci, root_stm_cp=None, root_stm_mate=1, depth=max(1, depth), pv_uci=[uci]), 1
        if child.is_stalemate() or child.is_insufficient_material():
            return _CandidateLine(uci=uci, root_stm_cp=0, root_stm_mate=None, depth=max(1, depth), pv_uci=[uci]), 1

        if depth > 0 and movetime_ms <= 0:
            res = self._engine.search_fen(child.fen(), depth=depth, stop_event=stop_event)
        else:
            res = self._engine.search_fen(
                child.fen(),
                depth=depth if depth > 0 else 64,
                movetime_ms=max(10, movetime_ms),
                stop_event=stop_event,
            )

        root_cp, root_mate = _child_to_root_stm(res.get("score_cp"), res.get("mate_in"))
        child_pv = [m for m in res.get("pv", []) if isinstance(m, str) and m != "0000"]
        pv_uci = [uci, *child_pv]
        line = _CandidateLine(
            uci=uci,
            root_stm_cp=root_cp,
            root_stm_mate=root_mate,
            depth=int(res.get("depth", 1)) + 1,
            pv_uci=pv_uci,
        )
        return line, int(res.get("nodes", 0))

    def analyze(
        self,
        fen: str,
        movetime_ms: int = 400,
        depth: int = 0,
        multipv: int = 3,
        stage: str = "deep",
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Analyze a FEN position and return White-perspective eval and up to 3 distinct lines."""
        t0 = time.perf_counter()
        if not isinstance(fen, str) or not fen.strip():
            raise ValueError("FEN must be a non-empty string")
        try:
            board = chess.Board(fen.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid FEN: {exc}") from exc

        if not board.is_valid():
            raise ValueError("Invalid chess position in FEN")

        clamped_multipv = max(1, min(3, int(multipv)))
        turn_str = "w" if board.turn == chess.WHITE else "b"
        legal_moves = list(board.legal_moves)

        if not legal_moves:
            if board.is_checkmate():
                reason = "checkmate"
                score_cp: int | None = None
                mate_in: int | None = 0
            else:
                reason = "stalemate"
                score_cp = 0
                mate_in = None
            return {
                "fen": board.fen(),
                "turn": turn_str,
                "profile": self.profile,
                "stage": stage,
                "depth": 0,
                "score_cp": score_cp,
                "mate_in": mate_in,
                "nodes": 0,
                "time_ms": max(1, int((time.perf_counter() - t0) * 1000)),
                "game_over": True,
                "game_over_reason": reason,
                "cancelled": self._is_stopped(stop_event),
                "lines": [],
            }

        use_fixed_depth = int(depth) > 0
        total_budget_ms = max(40, int(movetime_ms))
        primary_budget_ms = int(total_budget_ms * 0.68) if clamped_multipv > 1 and len(legal_moves) > 1 else total_budget_ms
        runner_budget_ms = max(20, total_budget_ms - primary_budget_ms)

        if use_fixed_depth:
            primary_res = self._engine.search_fen(board.fen(), depth=int(depth), stop_event=stop_event)
        else:
            primary_res = self._engine.search_fen(board.fen(), movetime_ms=max(20, primary_budget_ms), stop_event=stop_event)

        total_nodes = int(primary_res.get("nodes", 0))
        primary_uci = str(primary_res.get("bestmove", "0000"))
        if primary_uci == "0000" or chess.Move.from_uci(primary_uci) not in board.legal_moves:
            primary_uci = legal_moves[0].uci()

        primary_pv = [m for m in primary_res.get("pv", []) if isinstance(m, str) and m != "0000"]
        if not primary_pv or primary_pv[0] != primary_uci:
            primary_pv = [primary_uci]

        candidates: dict[str, _CandidateLine] = {
            primary_uci: _CandidateLine(
                uci=primary_uci,
                root_stm_cp=primary_res.get("score_cp"),
                root_stm_mate=primary_res.get("mate_in"),
                depth=int(primary_res.get("depth", 1)),
                pv_uci=primary_pv,
            )
        }

        remaining_moves = [mv for mv in legal_moves if mv.uci() != primary_uci]
        if clamped_multipv > 1 and remaining_moves and not self._is_stopped(stop_event):
            screen_depth = min(max(1, int(depth) - 1), 4) if use_fixed_depth else (3 if stage == "fast" else 4)
            screened: list[_CandidateLine] = []
            screen_deadline = time.perf_counter() + (runner_budget_ms * 0.45) / 1000.0

            for mv in remaining_moves:
                if self._is_stopped(stop_event):
                    break
                if not use_fixed_depth and len(screened) >= clamped_multipv and time.perf_counter() >= screen_deadline:
                    break
                line, nodes = self._evaluate_child_move(
                    board,
                    mv,
                    depth=screen_depth,
                    movetime_ms=0 if use_fixed_depth else 15,
                    stop_event=stop_event,
                )
                total_nodes += nodes
                screened.append(line)

            screened.sort(key=_move_strength_key, reverse=True)
            top_runners = screened[: clamped_multipv - 1]

            refine_depth = max(1, int(depth) - 2) if use_fixed_depth else 0
            per_runner_ms = max(20, int((runner_budget_ms * 0.55) / max(1, len(top_runners))))

            for runner in top_runners:
                if self._is_stopped(stop_event):
                    candidates[runner.uci] = runner
                    continue
                if runner.root_stm_mate == 1:
                    candidates[runner.uci] = runner
                    continue
                if use_fixed_depth and refine_depth <= screen_depth:
                    candidates[runner.uci] = runner
                    continue
                refined, nodes = self._evaluate_child_move(
                    board,
                    chess.Move.from_uci(runner.uci),
                    depth=refine_depth,
                    movetime_ms=0 if use_fixed_depth else per_runner_ms,
                    stop_event=stop_event,
                )
                total_nodes += nodes
                candidates[refined.uci] = refined

        ranked = sorted(candidates.values(), key=_move_strength_key, reverse=True)[:clamped_multipv]
        formatted_lines: list[dict[str, Any]] = []
        for idx, cand in enumerate(ranked, start=1):
            pv_uci, pv_san = _pv_to_san(board, cand.pv_uci)
            if not pv_uci:
                fallback_mv = chess.Move.from_uci(cand.uci)
                pv_uci = [cand.uci]
                pv_san = [board.san(fallback_mv)]
            w_cp, w_mate = _stm_to_white(board.turn, cand.root_stm_cp, cand.root_stm_mate)
            formatted_lines.append(
                {
                    "rank": idx,
                    "uci": pv_uci[0],
                    "san": pv_san[0],
                    "score_cp": w_cp,
                    "mate_in": w_mate,
                    "depth": cand.depth,
                    "pv_uci": pv_uci,
                    "pv_san": pv_san,
                }
            )

        top = formatted_lines[0]
        return {
            "fen": board.fen(),
            "turn": turn_str,
            "profile": self.profile,
            "stage": stage,
            "depth": top["depth"],
            "score_cp": top["score_cp"],
            "mate_in": top["mate_in"],
            "nodes": total_nodes,
            "time_ms": max(1, int((time.perf_counter() - t0) * 1000)),
            "game_over": False,
            "game_over_reason": None,
            "cancelled": self._is_stopped(stop_event),
            "lines": formatted_lines,
        }
