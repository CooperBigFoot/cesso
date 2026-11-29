"""Parallel dual-depth Stockfish relabeler producing 5-head + quiet-policy shards."""

from __future__ import annotations

import argparse
import atexit
import json
import multiprocessing as mp
import random
import re
import subprocess
from pathlib import Path

import chess

from catfish_train.dataset import ShardWriter, is_standard_legal_board

SCORE_CP_RE = re.compile(r"\bscore cp (-?\d+)")
SCORE_MATE_RE = re.compile(r"\bscore mate (-?\d+)")
WDL_RE = re.compile(r"\bwdl (\d+) (\d+) (\d+)")
MULTIPV_RE = re.compile(r"\bmultipv (\d+)")
PV_RE = re.compile(r"\bpv (\S+)")


class _UciProc:
    def __init__(self, sf_bin: str, *, hash_mb: int = 32, show_wdl: bool = True, multipv: int = 1) -> None:
        self.proc = subprocess.Popen(
            [sf_bin],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.send("uci")
        self._wait("uciok")
        self.send("setoption name Threads value 1")
        self.send(f"setoption name Hash value {hash_mb}")
        if show_wdl:
            self.send("setoption name UCI_ShowWDL value true")
        if multipv > 1:
            self.send(f"setoption name MultiPV value {multipv}")
        self.send("isready")
        self._wait("readyok")

    def send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait(self, token: str) -> list[str]:
        assert self.proc.stdout is not None
        lines: list[str] = []
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                break
            ln = ln.strip()
            lines.append(ln)
            if ln.startswith(token):
                break
        return lines

    def search_nodes(self, fen: str, nodes: int) -> list[str]:
        if self.proc.poll() is not None:
            raise BrokenPipeError("UCI engine exited unexpectedly")
        self.send(f"position fen {fen}")
        self.send(f"go nodes {nodes}")
        return self._wait("bestmove")

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def _parse_multipv_lines(lines: list[str]) -> dict[int, tuple[int, tuple[float, float, float] | None, str | None]]:
    out: dict[int, tuple[int, tuple[float, float, float] | None, str | None]] = {}
    for ln in lines:
        if not ln.startswith("info ") or "score " not in ln:
            continue
        mp_m = MULTIPV_RE.search(ln)
        mp_idx = int(mp_m.group(1)) if mp_m else 1
        cp_m = SCORE_CP_RE.search(ln)
        mt_m = SCORE_MATE_RE.search(ln)
        if cp_m:
            cp = max(-2500, min(2500, int(cp_m.group(1))))
        elif mt_m:
            m = int(mt_m.group(1))
            cp = 2500 if m > 0 else -2500
        else:
            continue
        wdl_m = WDL_RE.search(ln)
        wdl: tuple[float, float, float] | None = None
        if wdl_m:
            win_c, draw_c, loss_c = int(wdl_m.group(1)), int(wdl_m.group(2)), int(wdl_m.group(3))
            tot = max(1, win_c + draw_c + loss_c)
            wdl = (win_c / tot, draw_c / tot, loss_c / tot)
        pv_m = PV_RE.search(ln)
        pv1 = pv_m.group(1) if pv_m else None
        out[mp_idx] = (cp, wdl, pv1)
    return out


_SF_DEEP: _UciProc | None = None
_SF_SHALLOW: _UciProc | None = None


def _close_workers() -> None:
    global _SF_DEEP, _SF_SHALLOW
    if _SF_DEEP is not None:
        _SF_DEEP.close()
        _SF_DEEP = None
    if _SF_SHALLOW is not None:
        _SF_SHALLOW.close()
        _SF_SHALLOW = None


def _init_worker(sf_bin: str) -> None:
    global _SF_DEEP, _SF_SHALLOW
    _SF_DEEP = _UciProc(sf_bin, hash_mb=32, show_wdl=True, multipv=3)
    _SF_SHALLOW = _UciProc(sf_bin, hash_mb=8, show_wdl=False, multipv=1)
    atexit.register(_close_workers)


def _worker_relabel(args: tuple[list[dict], str, int, int]) -> list[tuple]:
    chunk, sf_bin, deep_nodes, shallow_nodes = args
    global _SF_DEEP, _SF_SHALLOW
    if _SF_DEEP is None or _SF_SHALLOW is None:
        _init_worker(sf_bin)
    assert _SF_DEEP is not None and _SF_SHALLOW is not None
    sf_deep = _SF_DEEP
    sf_shallow = _SF_SHALLOW
    results: list[tuple] = []
    for rec in chunk:
        fen = rec["fen"]
        try:
            board = chess.Board(fen)
        except ValueError:
            continue
        if not is_standard_legal_board(board) or board.is_game_over():
            continue
        try:
            deep_info = _parse_multipv_lines(sf_deep.search_nodes(fen, deep_nodes))
            if 1 not in deep_info:
                continue
            e_deep, wdl, best_uci = deep_info[1]
            if wdl is None:
                continue

            sh_info = _parse_multipv_lines(sf_shallow.search_nodes(fen, shallow_nodes))
            if 1 not in sh_info:
                continue
        except BrokenPipeError:
            _close_workers()
            _init_worker(sf_bin)
            sf_deep = _SF_DEEP
            sf_shallow = _SF_SHALLOW
            assert sf_deep is not None and sf_shallow is not None
            continue
        e_shallow = sh_info[1][0]

        delta_mirage = max(-400, min(400, e_deep - e_shallow))
        cp2 = deep_info[2][0] if 2 in deep_info else e_deep
        cp3 = deep_info[3][0] if 3 in deep_info else cp2
        gap12 = max(0, e_deep - cp2)
        gap13 = max(0, e_deep - cp3)
        boost_cliff = int(rec.get("boost_cliff", 0))
        mirage_cliff = 120 if abs(delta_mirage) >= 80 else 0
        sigma_cliff = max(0, min(600, int(round(gap12 * 0.8 + max(0, gap13 - gap12) * 0.3)) + mirage_cliff + boost_cliff))

        q_from, q_to = -1, -1
        if best_uci:
            try:
                mv = chess.Move.from_uci(best_uci)
                if mv in board.legal_moves and not board.is_capture(mv) and mv.promotion is None:
                    q_from = mv.from_square
                    q_to = mv.to_square
            except ValueError:
                pass

        results.append(
            (
                fen,
                wdl,
                e_deep,
                sigma_cliff,
                delta_mirage,
                q_from,
                q_to,
                float(rec.get("weight", 1.0)),
            )
        )
    return results


def relabel_fens(
    *,
    fens_jsonl: str | Path,
    out_dir: str | Path,
    sf_bin: str,
    workers: int = 12,
    deep_nodes: int = 12_000,
    shallow_nodes: int = 400,
    prefix: str = "relabeled",
) -> dict[str, int]:
    records: list[dict] = []
    with Path(fens_jsonl).open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                records.append(json.loads(ln))

    if not records:
        return {"input": 0, "written": 0}

    # Shuffle before chunking so consecutive game plies avoid Stockfish TT hits and balance compute
    random.Random(42).shuffle(records)
    chunk_size = 500
    chunks = [(records[i : i + chunk_size], sf_bin, deep_nodes, shallow_nodes) for i in range(0, len(records), chunk_size)]

    writer = ShardWriter(out_dir, prefix=prefix, max_rows=1_500_000)
    next_report = 10_000
    with mp.Pool(processes=workers, initializer=_init_worker, initargs=(sf_bin,)) as pool:
        for batch in pool.imap_unordered(_worker_relabel, chunks):
            for fen, wdl, e_deep, cliff, mirage, qf, qt, w in batch:
                writer.add(
                    chess.Board(fen),
                    wdl=wdl,
                    v_true_cp=e_deep,
                    sigma_cliff=cliff,
                    delta_mirage=mirage,
                    quiet_from=qf,
                    quiet_to=qt,
                    weight=w,
                )
            cur_rows = writer.total_written + len(writer._buf_occ)
            if cur_rows >= next_report:
                print(f"[relabel:{prefix}] {cur_rows}/{len(records)} rows", flush=True)
                next_report += 10_000
    writer.flush()
    return {"input": len(records), "written": writer.total_written}


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel dual-depth Stockfish relabeler")
    parser.add_argument("--fens-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sf-bin", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--deep-nodes", type=int, default=12_000)
    parser.add_argument("--shallow-nodes", type=int, default=400)
    parser.add_argument("--prefix", default="relabeled")
    args = parser.parse_args()
    res = relabel_fens(
        fens_jsonl=args.fens_jsonl,
        out_dir=args.out_dir,
        sf_bin=args.sf_bin,
        workers=args.workers,
        deep_nodes=args.deep_nodes,
        shallow_nodes=args.shallow_nodes,
        prefix=args.prefix,
    )
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
