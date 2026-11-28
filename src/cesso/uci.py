"""Standard UCI protocol loop for the cesso chess engine."""

from __future__ import annotations

import os
import sys
import threading

import chess

from cesso import __version__
from cesso.engine.profiles import PROFILES
from cesso.engine.search import Engine
from cesso.engine.syzygy import RootSyzygy

PROFILE_CHOICES = " ".join(f"var {name}" for name in sorted(PROFILES))


class UciServer:
    """Reads UCI commands from stdin and dispatches engine searches."""

    def __init__(self, stdin=None, stdout=None) -> None:
        self.stdin = stdin if stdin is not None else sys.stdin
        self.stdout = stdout if stdout is not None else sys.stdout
        self._out_lock = threading.Lock()
        self.engine = Engine(
            hash_mb=int(os.environ.get("CESSO_HASH", "32")),
            threads=int(os.environ.get("CESSO_THREADS", "1")),
            profile=os.environ.get("CESSO_PROFILE", "default"),
        )
        self.syzygy = RootSyzygy()
        self._current_fen: str = chess.STARTING_FEN
        self._current_moves: list[str] = []
        self._search_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._ponder_enabled = True

    def _emit(self, line: str) -> None:
        with self._out_lock:
            self.stdout.write(line + "\n")
            self.stdout.flush()

    def _stop_and_join(self) -> None:
        if self._search_thread is not None and self._search_thread.is_alive():
            self._stop_event.set()
            self.engine.request_stop()
            self._search_thread.join(timeout=5.0)
        self._search_thread = None

    def _handle_uci(self) -> None:
        self._emit(f"id name cesso {__version__}")
        self._emit("id author Nicolas Lazaro")
        self._emit("option name Hash type spin default 32 min 1 max 4096")
        self._emit("option name Threads type spin default 1 min 1 max 64")
        self._emit("option name Move Overhead type spin default 50 min 0 max 5000")
        self._emit("option name EvalProfile type combo default default " + PROFILE_CHOICES)
        self._emit("option name Contempt type spin default 0 min -200 max 200")
        self._emit("option name SyzygyPath type string default <empty>")
        self._emit("option name Ponder type check default true")
        self._emit("uciok")

    def _handle_setoption(self, tokens: list[str]) -> None:
        self._stop_and_join()
        try:
            name_idx = tokens.index("name") + 1
        except ValueError:
            return
        if "value" in tokens[name_idx:]:
            val_idx = tokens.index("value", name_idx)
            opt_name = " ".join(tokens[name_idx:val_idx]).strip().lower()
            opt_val = " ".join(tokens[val_idx + 1 :]).strip()
        else:
            opt_name = " ".join(tokens[name_idx:]).strip().lower()
            opt_val = ""

        if opt_name == "hash":
            self.engine.set_hash(int(opt_val))
        elif opt_name == "threads":
            self.engine.set_threads(int(opt_val))
        elif opt_name == "move overhead":
            self.engine.set_move_overhead(int(opt_val))
        elif opt_name == "evalprofile":
            try:
                self.engine.set_profile(opt_val)
            except KeyError as exc:
                self._emit(f"info string {exc}")
        elif opt_name == "contempt":
            self.engine.set_contempt(int(opt_val))
        elif opt_name == "syzygypath":
            if opt_val in ("", "<empty>"):
                self.syzygy.close()
            else:
                self.syzygy.load(opt_val)
        elif opt_name == "ponder":
            self._ponder_enabled = opt_val.lower() in ("true", "1", "yes")

    def _handle_position(self, tokens: list[str]) -> None:
        self._stop_and_join()
        if len(tokens) < 2:
            return
        idx = 1
        moves: list[str] = []
        if "moves" in tokens:
            m_idx = tokens.index("moves")
            moves = tokens[m_idx + 1 :]
            pos_tokens = tokens[idx:m_idx]
        else:
            pos_tokens = tokens[idx:]

        if not pos_tokens:
            return
        if pos_tokens[0] == "startpos":
            self._current_fen = chess.STARTING_FEN
            self._current_moves = list(moves)
            self.engine.set_startpos(moves)
        elif pos_tokens[0] == "fen":
            fen = " ".join(pos_tokens[1:])
            self._current_fen = fen
            self._current_moves = list(moves)
            self.engine.set_fen(fen, moves)

    def _parse_go(self, tokens: list[str]) -> dict[str, int | bool]:
        params: dict[str, int | bool] = {
            "depth": 64,
            "movetime_ms": 0,
            "nodes": 0,
            "wtime_ms": 0,
            "btime_ms": 0,
            "winc_ms": 0,
            "binc_ms": 0,
            "movestogo": 0,
            "ponder": False,
        }
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "infinite":
                params["depth"] = 64
                params["movetime_ms"] = 0
                i += 1
            elif tok == "ponder":
                params["ponder"] = True
                i += 1
            elif tok in ("depth", "nodes", "wtime", "btime", "winc", "binc", "movestogo", "movetime"):
                if i + 1 < len(tokens):
                    val = int(tokens[i + 1])
                    key = {
                        "movetime": "movetime_ms",
                        "wtime": "wtime_ms",
                        "btime": "btime_ms",
                        "winc": "winc_ms",
                        "binc": "binc_ms",
                    }.get(tok, tok)
                    params[key] = val
                    i += 2
                else:
                    i += 1
            else:
                i += 1
        return params

    def _emit_info(self, info: dict) -> None:
        if info.get("mate_in") is not None:
            score_str = f"score mate {info['mate_in']}"
        else:
            score_str = f"score cp {info.get('score_cp', 0)}"
        pv_str = " ".join(info.get("pv", []))
        self._emit(
            f"info depth {info['depth']} seldepth {info['seldepth']} "
            f"{score_str} nodes {info['nodes']} nps {info['nps']} "
            f"time {info['time_ms']} pv {pv_str}".rstrip()
        )

    def _run_search(self, params: dict[str, int | bool]) -> None:
        if self.syzygy.path and not params.get("ponder"):
            board = chess.Board(self._current_fen)
            for uci_m in self._current_moves:
                board.push_uci(uci_m)
            tb_hit = self.syzygy.probe_best_move(board.fen())
            if tb_hit is not None:
                best_uci, cp_score = tb_hit
                self._emit(f"info depth 1 seldepth 1 score cp {cp_score} nodes 1 nps 1 time 1 pv {best_uci}")
                self._emit(f"bestmove {best_uci}")
                return

        res = self.engine.search(
            depth=int(params["depth"]),
            movetime_ms=int(params["movetime_ms"]),
            nodes=int(params["nodes"]),
            wtime_ms=int(params["wtime_ms"]),
            btime_ms=int(params["btime_ms"]),
            winc_ms=int(params["winc_ms"]),
            binc_ms=int(params["binc_ms"]),
            movestogo=int(params["movestogo"]),
            ponder=bool(params.get("ponder", False)),
            info_cb=self._emit_info,
            stop_event=self._stop_event,
        )
        ponder_mv = res.get("ponder") if self._ponder_enabled else None
        if ponder_mv and res["bestmove"] != "0000":
            self._emit(f"bestmove {res['bestmove']} ponder {ponder_mv}")
        else:
            self._emit(f"bestmove {res['bestmove']}")

    def _handle_go(self, tokens: list[str]) -> None:
        self._stop_and_join()
        params = self._parse_go(tokens)
        self._stop_event.clear()
        self.engine.prepare_search(bool(params.get("ponder", False)))
        self._search_thread = threading.Thread(target=self._run_search, args=(params,), daemon=True)
        self._search_thread.start()

    def run(self) -> int:
        while True:
            raw = self.stdin.readline()
            if not raw:
                self._stop_and_join()
                break
            line = raw.strip()
            if not line:
                continue
            tokens = line.split()
            cmd = tokens[0]
            if cmd == "uci":
                self._handle_uci()
            elif cmd == "isready":
                self._emit("readyok")
            elif cmd == "ucinewgame":
                self._stop_and_join()
                self.engine.clear_hash()
            elif cmd == "setoption":
                self._handle_setoption(tokens)
            elif cmd == "position":
                self._handle_position(tokens)
            elif cmd == "go":
                self._handle_go(tokens)
            elif cmd == "ponderhit":
                self.engine.ponderhit()
            elif cmd == "stop":
                self._stop_and_join()
            elif cmd == "quit":
                self._stop_and_join()
                break
        self.syzygy.close()
        return 0


def main() -> int:
    return UciServer().run()


if __name__ == "__main__":
    raise SystemExit(main())
