"""Compact columnar chess shard storage and vectorized HalfKA_hm feature encoding."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import torch
from torch.utils.data import Dataset

# Piece order matches cesso.engine.attacks: PAWN=0, KNIGHT=1, BISHOP=2, ROOK=3, QUEEN=4, KING=5
CHESS_TO_CESSO_PIECE = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}


def king_bucket_and_mirror(ksq: int, persp_is_black: bool) -> tuple[int, int]:
    p_ksq = (ksq ^ 56) if persp_is_black else ksq
    mirror = 1 if (p_ksq & 7) >= 4 else 0
    m_ksq = (p_ksq ^ 7) if mirror else p_ksq
    rank = m_ksq >> 3
    file_idx = m_ksq & 7
    bucket = (rank >> 1) * 2 + (file_idx >> 1)
    return bucket, mirror


def rel_square(sq: int, persp_is_black: bool, mirror: int) -> int:
    r = (sq ^ 56) if persp_is_black else sq
    return (r ^ 7) if mirror else r


def encode_board_features(board: chess.Board) -> dict[str, object]:
    """Encode one python-chess Board identically to nnue.pyx."""
    stm = 0 if board.turn == chess.WHITE else 1
    nstm = stm ^ 1

    wk_sq = board.king(chess.WHITE) or 0
    bk_sq = board.king(chess.BLACK) or 0
    ksqs = (wk_sq, bk_sq)

    small_by_persp: list[list[int]] = [[], []]
    big_by_persp: list[list[int]] = [[], []]
    bm = [king_bucket_and_mirror(ksqs[0], False), king_bucket_and_mirror(ksqs[1], True)]

    for sq, piece in board.piece_map().items():
        c = 0 if piece.color == chess.WHITE else 1
        p = CHESS_TO_CESSO_PIECE[piece.piece_type]
        for persp in (0, 1):
            rel_c = 0 if c == persp else 1
            s_sq = (sq ^ 56) if persp == 1 else sq
            small_by_persp[persp].append((rel_c * 6 + p) * 64 + s_sq)
            b_k, mir = bm[persp]
            b_sq = s_sq ^ 7 if mir else s_sq
            big_by_persp[persp].append(b_k * 768 + (rel_c * 6 + p) * 64 + b_sq)

    n_pieces = len(board.piece_map())
    out_bucket = max(0, min(7, (n_pieces - 2) // 4))
    return {
        "small_stm": small_by_persp[stm],
        "small_nstm": small_by_persp[nstm],
        "big_stm": big_by_persp[stm],
        "big_nstm": big_by_persp[nstm],
        "out_bucket": out_bucket,
        "stm_mirror": bm[stm][1],
    }


def is_standard_legal_board(board: chess.Board) -> bool:
    """Ensure position fits standard chess rules (<= 32 pieces, both kings, valid counts)."""
    pmap = board.piece_map()
    if len(pmap) > 32 or len(pmap) < 2:
        return False
    return board.is_valid()


def pack_board_to_occ_nibbles(board: chess.Board) -> tuple[int, bytes, int]:
    """Pack piece placement into (occ: uint64, nibbles: 16 bytes, stm: 0|1)."""
    pmap = board.piece_map()
    if len(pmap) > 32:
        raise ValueError(f"Board has {len(pmap)} pieces (> 32 max for nibble packing)")
    if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
        raise ValueError("Board must contain both white and black kings")
    occ = 0
    nibbles = bytearray(16)
    idx = 0
    for sq in sorted(pmap):
        piece = pmap[sq]
        c = 0 if piece.color == chess.WHITE else 1
        p = CHESS_TO_CESSO_PIECE[piece.piece_type]
        code = c * 6 + p  # 0..11
        occ |= 1 << sq
        byte_i = idx >> 1
        if idx & 1:
            nibbles[byte_i] |= code << 4
        else:
            nibbles[byte_i] = code
        idx += 1
    stm = 0 if board.turn == chess.WHITE else 1
    return occ, bytes(nibbles), stm


class ShardWriter:
    """Streams records and writes compact columnar numpy shards."""

    def __init__(self, out_dir: str | Path, prefix: str = "shard", max_rows: int = 2_000_000) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_rows = max_rows
        self._part = 0
        self._buf_occ: list[int] = []
        self._buf_nib: list[bytes] = []
        self._buf_stm: list[int] = []
        self._buf_wdl: list[tuple[float, float, float]] = []
        self._buf_v: list[int] = []
        self._buf_cliff: list[int] = []
        self._buf_mirage: list[int] = []
        self._buf_qf: list[int] = []
        self._buf_qt: list[int] = []
        self._buf_w: list[float] = []
        self.total_written = 0
        self.shard_paths: list[str] = []

    def add_packed(
        self,
        occ: int,
        nib: bytes,
        stm: int,
        *,
        wdl: tuple[float, float, float],
        v_true_cp: int,
        sigma_cliff: int = -1,
        delta_mirage: int = 32767,
        quiet_from: int = -1,
        quiet_to: int = -1,
        weight: float = 1.0,
    ) -> None:
        self._buf_occ.append(occ)
        self._buf_nib.append(nib)
        self._buf_stm.append(stm)
        self._buf_wdl.append(wdl)
        self._buf_v.append(max(-2500, min(2500, int(v_true_cp))))
        self._buf_cliff.append(int(sigma_cliff))
        self._buf_mirage.append(int(delta_mirage))
        self._buf_qf.append(int(quiet_from))
        self._buf_qt.append(int(quiet_to))
        self._buf_w.append(float(weight))
        if len(self._buf_occ) >= self.max_rows:
            self.flush()

    def add(
        self,
        board: chess.Board,
        *,
        wdl: tuple[float, float, float],
        v_true_cp: int,
        sigma_cliff: int = -1,
        delta_mirage: int = 32767,
        quiet_from: int = -1,
        quiet_to: int = -1,
        weight: float = 1.0,
    ) -> None:
        occ, nib, stm = pack_board_to_occ_nibbles(board)
        self.add_packed(
            occ,
            nib,
            stm,
            wdl=wdl,
            v_true_cp=v_true_cp,
            sigma_cliff=sigma_cliff,
            delta_mirage=delta_mirage,
            quiet_from=quiet_from,
            quiet_to=quiet_to,
            weight=weight,
        )

    def flush(self) -> None:
        n = len(self._buf_occ)
        if n == 0:
            return
        sdir = self.out_dir / f"{self.prefix}_{self._part:04d}"
        sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / "occ.npy", np.array(self._buf_occ, dtype=np.uint64))
        nib_arr = np.frombuffer(b"".join(self._buf_nib), dtype=np.uint8).reshape(n, 16)
        np.save(sdir / "nibbles.npy", nib_arr)
        np.save(sdir / "stm.npy", np.array(self._buf_stm, dtype=np.uint8))
        np.save(sdir / "wdl.npy", np.array(self._buf_wdl, dtype=np.float16))
        np.save(sdir / "v_true.npy", np.array(self._buf_v, dtype=np.int16))
        np.save(sdir / "sigma_cliff.npy", np.array(self._buf_cliff, dtype=np.int16))
        np.save(sdir / "delta_mirage.npy", np.array(self._buf_mirage, dtype=np.int16))
        np.save(sdir / "quiet_from.npy", np.array(self._buf_qf, dtype=np.int8))
        np.save(sdir / "quiet_to.npy", np.array(self._buf_qt, dtype=np.int8))
        np.save(sdir / "weight.npy", np.array(self._buf_w, dtype=np.float16))
        (sdir / "meta.json").write_text(json.dumps({"rows": n}), encoding="utf-8")

        self.shard_paths.append(str(sdir))
        self.total_written += n
        self._part += 1
        self._buf_occ.clear()
        self._buf_nib.clear()
        self._buf_stm.clear()
        self._buf_wdl.clear()
        self._buf_v.clear()
        self._buf_cliff.clear()
        self._buf_mirage.clear()
        self._buf_qf.clear()
        self._buf_qt.clear()
        self._buf_w.clear()


class CatfishShardDataset(Dataset):
    """Columnar dataset supporting RAM preload (fast L4 batching) or memmapped shards."""

    _KEYS = (
        "occ",
        "nibbles",
        "stm",
        "wdl",
        "v_true",
        "sigma_cliff",
        "delta_mirage",
        "quiet_from",
        "quiet_to",
        "weight",
    )

    def __init__(self, shard_dirs: list[str | Path], preload_ram: bool = True) -> None:
        self.preload_ram = preload_ram
        self.shards: list[dict[str, np.ndarray]] = []
        self.cum_sizes: list[int] = []
        self._arrays: dict[str, np.ndarray] | None = None
        total = 0
        mmap_mode = None if preload_ram else "r"
        for sd in shard_dirs:
            p = Path(sd)
            if not (p / "occ.npy").is_file():
                continue
            d = {k: np.load(p / f"{k}.npy", mmap_mode=mmap_mode) for k in self._KEYS}
            n = len(d["occ"])
            if n > 0:
                self.shards.append(d)
                total += n
                self.cum_sizes.append(total)
        self.total_rows = total
        self._cum_arr = np.array(self.cum_sizes, dtype=np.int64)
        if preload_ram and self.shards:
            self._arrays = {
                k: np.ascontiguousarray(np.concatenate([sh[k] for sh in self.shards], axis=0))
                for k in self._KEYS
            }
            self.shards.clear()

    def __len__(self) -> int:
        return self.total_rows

    def __getitem__(self, idx: int) -> int:
        return idx

    def fetch_batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        """Vectorized batch decode directly from RAM or memmapped shards into EmbeddingBag inputs."""
        bsz = len(indices)
        if self._arrays is not None:
            arrs = self._arrays
            occ = arrs["occ"][indices]
            nib = arrs["nibbles"][indices]
            stm = arrs["stm"][indices].astype(np.int64, copy=False)
            wdl = arrs["wdl"][indices].astype(np.float32, copy=False)
            v_true = arrs["v_true"][indices].astype(np.float32, copy=False)
            sigma_cliff = arrs["sigma_cliff"][indices].astype(np.float32, copy=False)
            delta_mirage = arrs["delta_mirage"][indices].astype(np.float32, copy=False)
            q_from = arrs["quiet_from"][indices].astype(np.int64, copy=False)
            q_to = arrs["quiet_to"][indices].astype(np.int64, copy=False)
            weight = arrs["weight"][indices].astype(np.float32, copy=False)
        else:
            shard_ids = np.searchsorted(self._cum_arr, indices, side="right")

            occ = np.empty(bsz, dtype=np.uint64)
            nib = np.empty((bsz, 16), dtype=np.uint8)
            stm = np.empty(bsz, dtype=np.int64)
            wdl = np.empty((bsz, 3), dtype=np.float32)
            v_true = np.empty(bsz, dtype=np.float32)
            sigma_cliff = np.empty(bsz, dtype=np.float32)
            delta_mirage = np.empty(bsz, dtype=np.float32)
            q_from = np.empty(bsz, dtype=np.int64)
            q_to = np.empty(bsz, dtype=np.int64)
            weight = np.empty(bsz, dtype=np.float32)

            for sid in np.unique(shard_ids):
                mask = shard_ids == sid
                base = 0 if sid == 0 else int(self.cum_sizes[sid - 1])
                loc = indices[mask] - base
                sh = self.shards[sid]
                occ[mask] = sh["occ"][loc]
                nib[mask] = sh["nibbles"][loc]
                stm[mask] = sh["stm"][loc]
                wdl[mask] = sh["wdl"][loc]
                v_true[mask] = sh["v_true"][loc]
                sigma_cliff[mask] = sh["sigma_cliff"][loc]
                delta_mirage[mask] = sh["delta_mirage"][loc]
                q_from[mask] = sh["quiet_from"][loc]
                q_to[mask] = sh["quiet_to"][loc]
                weight[mask] = sh["weight"][loc]

        # Unpack occ bitboards (B, 64) little-endian -> active (row, sq)
        occ_le = occ.astype("<u8", copy=False).view(np.uint8).reshape(bsz, 8)
        bits = np.unpackbits(occ_le, axis=1, bitorder="little")  # (B, 64)
        row_idx, sq_idx = np.nonzero(bits)
        counts = bits.sum(axis=1, dtype=np.int64)

        # Recover piece codes (0..11) from nibbles in LSB order per row
        low_nib = (nib & 0x0F).astype(np.int64)
        high_nib = (nib >> 4).astype(np.int64)
        codes_flat = np.empty((bsz, 32), dtype=np.int64)
        codes_flat[:, 0::2] = low_nib
        codes_flat[:, 1::2] = high_nib

        # Local piece ordinal within each board (0..counts[r]-1)
        offsets = np.zeros(bsz, dtype=np.int64)
        np.cumsum(counts[:-1], out=offsets[1:])
        piece_ord = np.arange(len(row_idx), dtype=np.int64) - offsets[row_idx]
        codes = codes_flat[row_idx, piece_ord]  # (M,) in 0..11

        # White pieces: 0..5 (king=5); Black pieces: 6..11 (king=11)
        wksq = np.zeros(bsz, dtype=np.int64)
        bksq = np.zeros(bsz, dtype=np.int64)
        wk_mask = codes == 5
        bk_mask = codes == 11
        wksq[row_idx[wk_mask]] = sq_idx[wk_mask]
        bksq[row_idx[bk_mask]] = sq_idx[bk_mask]

        # Compute king bucket + mirror per perspective (white=0, black=1)
        w_mir = ((wksq & 7) >= 4).astype(np.int64)
        w_mksq = wksq ^ (w_mir * 7)
        w_bkt = ((w_mksq >> 4) * 2) + ((w_mksq & 7) >> 1)

        bp_ksq = bksq ^ 56
        b_mir = ((bp_ksq & 7) >= 4).astype(np.int64)
        b_mksq = bp_ksq ^ (b_mir * 7)
        b_bkt = ((b_mksq >> 4) * 2) + ((b_mksq & 7) >> 1)

        p_stm = stm[row_idx]
        p_nstm = p_stm ^ 1
        c_piece = codes // 6
        p_type = codes % 6

        # SmallNet indices
        s_rel_c_stm = (c_piece != p_stm).astype(np.int64)
        s_sq_stm = sq_idx ^ (p_stm * 56)
        small_stm = (s_rel_c_stm * 6 + p_type) * 64 + s_sq_stm

        s_rel_c_nstm = (c_piece != p_nstm).astype(np.int64)
        s_sq_nstm = sq_idx ^ (p_nstm * 56)
        small_nstm = (s_rel_c_nstm * 6 + p_type) * 64 + s_sq_nstm

        # BigNet HalfKA_hm indices
        stm_bkt = np.where(p_stm == 0, w_bkt[row_idx], b_bkt[row_idx])
        stm_mir = np.where(p_stm == 0, w_mir[row_idx], b_mir[row_idx])
        big_stm = stm_bkt * 768 + (s_rel_c_stm * 6 + p_type) * 64 + (s_sq_stm ^ (stm_mir * 7))

        nstm_bkt = np.where(p_nstm == 0, w_bkt[row_idx], b_bkt[row_idx])
        nstm_mir = np.where(p_nstm == 0, w_mir[row_idx], b_mir[row_idx])
        big_nstm = nstm_bkt * 768 + (s_rel_c_nstm * 6 + p_type) * 64 + (s_sq_nstm ^ (nstm_mir * 7))

        # Quiet policy coordinates (STM perspective + STM king mirror)
        board_stm_mir = np.where(stm == 0, w_mir, b_mir)
        rel_qf = np.where(q_from >= 0, (q_from ^ (stm * 56)) ^ (board_stm_mir * 7), -1)
        rel_qt = np.where(q_to >= 0, (q_to ^ (stm * 56)) ^ (board_stm_mir * 7), -1)

        out_bucket = np.clip((counts - 2) // 4, 0, 7)

        return {
            "offsets": torch.from_numpy(offsets),
            "small_stm": torch.from_numpy(small_stm),
            "small_nstm": torch.from_numpy(small_nstm),
            "big_stm": torch.from_numpy(big_stm),
            "big_nstm": torch.from_numpy(big_nstm),
            "out_bucket": torch.from_numpy(out_bucket),
            "wdl": torch.from_numpy(wdl),
            "v_true": torch.from_numpy(v_true),
            "sigma_cliff": torch.from_numpy(sigma_cliff),
            "delta_mirage": torch.from_numpy(delta_mirage),
            "quiet_from": torch.from_numpy(rel_qf),
            "quiet_to": torch.from_numpy(rel_qt),
            "weight": torch.from_numpy(weight),
        }
