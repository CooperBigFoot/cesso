import subprocess
import sys
import time
from pathlib import Path

import chess

REPO_ROOT = Path(__file__).resolve().parents[1]


def _spawn_uci() -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-m", "cesso.uci"],
        cwd=str(REPO_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


def _read_until(proc: subprocess.Popen[str], prefix: str, timeout: float = 5.0) -> list[str]:
    assert proc.stdout is not None
    lines: list[str] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        line = line.rstrip("\r\n")
        lines.append(line)
        if line == prefix or line.startswith(prefix + " "):
            return lines
    raise AssertionError(f"Timed out waiting for '{prefix}'. Got lines: {lines}")


def test_uci_handshake_options_and_search() -> None:
    proc = _spawn_uci()
    try:
        assert proc.stdin is not None
        proc.stdin.write("uci\n")
        proc.stdin.flush()
        uci_lines = _read_until(proc, "uciok")
        joined = "\n".join(uci_lines)
        assert "id name cesso" in joined
        assert "id author" in joined
        for opt in ("Hash", "Threads", "Move Overhead", "EvalProfile", "Contempt", "SyzygyPath", "Ponder"):
            assert f"option name {opt}" in joined

        proc.stdin.write("setoption name hash value 16\n")
        proc.stdin.write("setoption name threads value 1\n")
        proc.stdin.write("setoption name evalprofile value sharp\n")
        proc.stdin.write("setoption name contempt value 15\n")
        proc.stdin.write("setoption name move overhead value 25\n")
        proc.stdin.write("setoption name ponder value true\n")
        proc.stdin.write("isready\n")
        proc.stdin.flush()
        ready_lines = _read_until(proc, "readyok")
        assert ready_lines[-1] == "readyok"

        proc.stdin.write("ucinewgame\n")
        proc.stdin.write("position startpos moves e2e4 e7e5 g1f3 b8c6\n")
        proc.stdin.write("go depth 5\n")
        proc.stdin.flush()
        search_lines = _read_until(proc, "bestmove")
        assert any(ln.startswith("info depth ") and " nps " in ln and " pv " in ln for ln in search_lines)
        best_parts = search_lines[-1].split()
        best = best_parts[1]
        board = chess.Board()
        for mv in ("e2e4", "e7e5", "g1f3", "b8c6"):
            board.push_uci(mv)
        assert best in {m.uci() for m in board.legal_moves}
        if "ponder" in best_parts:
            p_move = best_parts[best_parts.index("ponder") + 1]
            board_after = board.copy()
            board_after.push_uci(best)
            assert p_move in {m.uci() for m in board_after.legal_moves}

        # Clock-based go command
        fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
        proc.stdin.write(f"position fen {fen}\n")
        proc.stdin.write("go wtime 5000 btime 5000 winc 100 binc 100\n")
        proc.stdin.flush()
        clock_lines = _read_until(proc, "bestmove")
        best_clock = clock_lines[-1].split()[1]
        assert best_clock in {m.uci() for m in chess.Board(fen).legal_moves}

        # Infinite + stop
        proc.stdin.write("position startpos\n")
        proc.stdin.write("go infinite\n")
        proc.stdin.flush()
        time.sleep(0.1)
        t0 = time.monotonic()
        proc.stdin.write("stop\n")
        proc.stdin.flush()
        inf_lines = _read_until(proc, "bestmove", timeout=2.0)
        assert time.monotonic() - t0 < 0.8
        assert inf_lines[-1].split()[1] in {m.uci() for m in chess.Board().legal_moves}

        # Ponder miss: go ponder -> stop
        proc.stdin.write("position startpos\n")
        proc.stdin.write("go ponder wtime 5000 btime 5000 winc 100 binc 100\n")
        proc.stdin.flush()
        time.sleep(0.12)
        t0 = time.monotonic()
        proc.stdin.write("stop\n")
        proc.stdin.flush()
        pm_lines = _read_until(proc, "bestmove", timeout=2.0)
        assert time.monotonic() - t0 < 0.6
        assert pm_lines[-1].split()[1] in {m.uci() for m in chess.Board().legal_moves}

        # Ponder hit: go ponder -> ponderhit -> emits bestmove when timed search completes
        proc.stdin.write("position startpos\n")
        proc.stdin.write("go ponder wtime 2000 btime 2000 winc 50 binc 50\n")
        proc.stdin.flush()
        time.sleep(0.1)
        proc.stdin.write("ponderhit\n")
        proc.stdin.flush()
        ph_lines = _read_until(proc, "bestmove", timeout=3.0)
        assert ph_lines[-1].split()[1] in {m.uci() for m in chess.Board().legal_moves}

        proc.stdin.write("quit\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=2.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_ponderhit_before_search_entry_does_not_lose_signal() -> None:
    from cesso.engine.search import Engine

    # Direct deterministic reproduction of the go-ponder -> immediate ponderhit race
    eng = Engine(hash_mb=16, threads=1, profile="default")
    eng.prepare_search(True)
    eng.ponderhit()
    res = eng.search(wtime_ms=600, btime_ms=600, winc_ms=50, binc_ms=50, ponder=True)
    assert res["bestmove"] != "0000"

    # Also test back-to-back UCI commands without any sleep
    proc = _spawn_uci()
    try:
        assert proc.stdin is not None
        proc.stdin.write("uci\n")
        proc.stdin.flush()
        _read_until(proc, "uciok")

        for _ in range(3):
            proc.stdin.write(
                "position startpos\n"
                "go ponder wtime 800 btime 800 winc 50 binc 50\n"
                "ponderhit\n"
            )
            proc.stdin.flush()
            lines = _read_until(proc, "bestmove", timeout=3.0)
            assert lines[-1].split()[1] in {m.uci() for m in chess.Board().legal_moves}

        proc.stdin.write(
            "position startpos\n"
            "go ponder wtime 5000 btime 5000\n"
            "stop\n"
        )
        proc.stdin.flush()
        stop_lines = _read_until(proc, "bestmove", timeout=2.0)
        assert stop_lines[-1].split()[1] in {m.uci() for m in chess.Board().legal_moves}

        proc.stdin.write("quit\n")
        proc.stdin.flush()
        assert proc.wait(timeout=2.0) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
