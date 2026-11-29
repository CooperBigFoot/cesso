"""Quantized CFSH v1 .bin weight exporter and PyTorch-vs-Cython parity verifier."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import chess
import numpy as np
import torch

from catfish_train.dataset import encode_board_features
from catfish_train.model import CatfishBigNet, CatfishSmallNet

QA = 255.0
Q_L1 = 64.0
Q_SKIP = 512.0
Q_HEAD = 512.0
Q_POL = 64.0
Q_SQ_SCALE = (255.0 * 255.0 / 256.0) * Q_SKIP  # 130050.0


def _quant_i16(arr: np.ndarray, scale: float, lo: int = -32767, hi: int = 32767) -> np.ndarray:
    q = np.rint(arr * scale)
    return np.clip(q, lo, hi).astype("<i2")


def _quant_i8(arr: np.ndarray, scale: float, lo: int = -127, hi: int = 127) -> np.ndarray:
    q = np.rint(arr * scale)
    return np.clip(q, lo, hi).astype("i1")


def _quant_i32(arr: np.ndarray, scale: float) -> np.ndarray:
    q = np.rint(arr * scale)
    return np.clip(q, -2_000_000_000, 2_000_000_000).astype("<i4")


def export_cfsh_v1(
    small_net: CatfishSmallNet,
    big_net: CatfishBigNet,
    out_path: str | Path,
) -> Path:
    """Export trained Small + Big networks to compact quantized CFSH v1 .bin file."""
    small_net.eval()
    big_net.eval()

    with torch.no_grad():
        s_ft_w = _quant_i16(small_net.ft.weight.detach().cpu().numpy(), QA, -510, 510)
        s_ft_b = _quant_i16(small_net.ft_bias.detach().cpu().numpy(), QA, -510, 510)
        s_out_w = _quant_i16(small_net.out_w.detach().cpu().numpy(), Q_SKIP, -32256, 32256)
        s_out_b = _quant_i32(small_net.out_b.detach().cpu().numpy(), Q_SQ_SCALE)

        b_ft_w = _quant_i16(big_net.merged_ft_weight().detach().cpu().numpy(), QA, -510, 510)
        b_ft_b = _quant_i16(big_net.ft_bias.detach().cpu().numpy(), QA, -510, 510)
        l1_w = _quant_i8(big_net.l1_w.detach().cpu().numpy(), Q_L1, -127, 127)
        l1_b = _quant_i32(big_net.l1_b.detach().cpu().numpy(), QA * Q_L1)
        wdl_skip_w = _quant_i16(big_net.wdl_skip_w.detach().cpu().numpy(), Q_SKIP, -16384, 16384)
        head_w = _quant_i16(big_net.head_w.detach().cpu().numpy(), Q_HEAD, -32256, 32256)
        head_b = _quant_i32(big_net.head_b.detach().cpu().numpy(), QA * Q_HEAD)
        pol_from_w = _quant_i16(big_net.pol_from_w.detach().cpu().numpy(), Q_POL)
        pol_from_b = _quant_i32(big_net.pol_from_b.detach().cpu().numpy(), QA * Q_POL)
        pol_to_w = _quant_i16(big_net.pol_to_w.detach().cpu().numpy(), Q_POL)
        pol_to_b = _quant_i32(big_net.pol_to_b.detach().cpu().numpy(), QA * Q_POL)

    header = struct.pack("<4s7I", b"CFSH", 1, 64, 8, 256, 32, 8, 3)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        for arr in (
            s_ft_w, s_ft_b, s_out_w, s_out_b,
            b_ft_w, b_ft_b, l1_w, l1_b,
            wdl_skip_w, head_w, head_b,
            pol_from_w, pol_from_b, pol_to_w, pol_to_b,
        ):
            f.write(np.ascontiguousarray(arr).tobytes())
    return out


def verify_cython_parity(
    small_net: CatfishSmallNet,
    big_net: CatfishBigNet,
    bin_path: str | Path,
    fens: list[str] | None = None,
) -> dict[str, float]:
    """Compare PyTorch float outputs against compiled nogil Cython inference."""
    from catfish.engine.nnue import NnueNetwork

    if fens is None:
        fens = [
            chess.STARTING_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 b - - 0 10",
            "2r2rk1/1p1qbppp/p2p1n2/3Pp3/4P3/1NN1BP2/PPPQ2PP/2KR3R b - - 0 14",
            "4k3/2P5/8/8/8/8/5p2/4K3 w - - 0 1",
        ]

    c_net = NnueNetwork.from_file(str(bin_path))
    small_net.eval()
    big_net.eval()

    small_errs: list[float] = []
    v_errs: list[float] = []
    wdl_errs: list[float] = []
    cliff_errs: list[float] = []
    mirage_errs: list[float] = []

    with torch.no_grad():
        for fen in fens:
            board = chess.Board(fen)
            feats = encode_board_features(board)
            b_t = torch.tensor([feats["out_bucket"]], dtype=torch.long)

            s_stm = torch.tensor(feats["small_stm"], dtype=torch.long)
            s_nstm = torch.tensor(feats["small_nstm"], dtype=torch.long)
            s_off = torch.tensor([0], dtype=torch.long)
            pt_small = float(small_net(s_stm, s_off, s_nstm, s_off, b_t).item())

            b_stm = torch.tensor(feats["big_stm"], dtype=torch.long)
            b_nstm = torch.tensor(feats["big_nstm"], dtype=torch.long)
            pt_big = big_net(b_stm, s_off, b_nstm, s_off, b_t, compute_policy=False)

            cy = c_net.eval_fen(fen, include_policy=False)

            small_errs.append(abs(pt_small - cy["small_cp"]))
            v_errs.append(abs(float(pt_big["v_true_cp"].item()) - cy["v_true"]))
            pt_probs = pt_big["wdl_probs"][0].cpu().numpy()
            wdl_errs.append(
                float(
                    (abs(pt_probs[0] - cy["p_win"]) + abs(pt_probs[1] - cy["p_draw"]) + abs(pt_probs[2] - cy["p_loss"]))
                    / 3.0
                )
            )
            cliff_errs.append(abs(float(pt_big["sigma_cliff_cp"].item()) - cy["sigma_cliff"]))
            mirage_errs.append(abs(float(pt_big["delta_mirage_cp"].item()) - cy["delta_mirage"]))

    return {
        "n_positions": float(len(fens)),
        "small_mae_cp": sum(small_errs) / len(small_errs),
        "v_true_mae_cp": sum(v_errs) / len(v_errs),
        "v_true_max_cp": max(v_errs),
        "wdl_prob_mae": sum(wdl_errs) / len(wdl_errs),
        "sigma_cliff_mae_cp": sum(cliff_errs) / len(cliff_errs),
        "delta_mirage_mae_cp": sum(mirage_errs) / len(mirage_errs),
    }


def main() -> int:
    """Smoke-test export + parity on random QAT-clamped networks."""
    small = CatfishSmallNet()
    big = CatfishBigNet()
    small.clamp_qat_()
    big.clamp_qat_()
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "smoke.bin"
        export_cfsh_v1(small, big, p)
        stats = verify_cython_parity(small, big, p)
        print("Parity smoke test:", {k: round(v, 5) if not math.isnan(v) else v for k, v in stats.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
