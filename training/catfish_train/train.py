"""CUDA training loop for CatfishBigNet and distilled CatfishSmallNet with CFSH v1 export."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from catfish_train.dataset import CatfishShardDataset
from catfish_train.export_bin import export_cfsh_v1, verify_cython_parity
from catfish_train.model import CatfishBigNet, CatfishSmallNet


def _discover_shards(shard_roots: list[str]) -> list[Path]:
    dirs: list[Path] = []
    for root in shard_roots:
        p = Path(root)
        if (p / "occ.npy").is_file():
            dirs.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_dir() and (child / "occ.npy").is_file():
                    dirs.append(child)
    return dirs


def _to_device_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _iter_prefetched_batches(
    ds: CatfishShardDataset,
    indices: np.ndarray,
    batch_size: int,
    executor: ThreadPoolExecutor,
):
    slices = [indices[start : start + batch_size] for start in range(0, len(indices), batch_size)]
    if not slices:
        return
    pending = [executor.submit(ds.fetch_batch, sl) for sl in slices[:2]]
    next_i = 2
    for fut in pending:
        yield fut.result()
        if next_i < len(slices):
            pending.append(executor.submit(ds.fetch_batch, slices[next_i]))
            next_i += 1


def train_models(
    *,
    shard_roots: list[str],
    out_dir: str | Path,
    epochs: int = 20,
    batch_size: int = 8192,
    lr: float = 1.5e-3,
    init_ckpt: str | None = None,
    val_fraction: float = 0.02,
    seed: int = 42,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_dirs = _discover_shards(shard_roots)
    if not shard_dirs:
        raise RuntimeError(f"No shards found in {shard_roots}")

    ds = CatfishShardDataset(shard_dirs, preload_ram=True)
    n_total = len(ds)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_val = min(100_000, max(2048, int(n_total * val_fraction)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    big = CatfishBigNet().to(device)
    small = CatfishSmallNet().to(device)
    if init_ckpt and Path(init_ckpt).is_file():
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=True)
        big.load_state_dict(ckpt["big"])
        small.load_state_dict(ckpt["small"])

    opt_big = torch.optim.AdamW(
        [
            {"params": [big.base_ft.weight, big.ft_bias], "weight_decay": 0.0},
            {"params": [big.ft.weight], "lr": lr * 0.25, "weight_decay": 2e-2},
            {"params": [big.wdl_skip_w], "weight_decay": 1e-4},
            {
                "params": [
                    big.l1_w,
                    big.l1_b,
                    big.head_w,
                    big.head_b,
                    big.pol_from_w,
                    big.pol_from_b,
                    big.pol_to_w,
                    big.pol_to_b,
                ],
                "weight_decay": 5e-3,
            },
        ],
        lr=lr,
    )
    opt_small = torch.optim.AdamW(
        [
            {"params": [small.ft.weight, small.ft_bias], "weight_decay": 0.0},
            {"params": [p for n, p in small.named_parameters() if n not in ("ft.weight", "ft_bias")], "weight_decay": 1e-5},
        ],
        lr=lr * 1.2,
    )

    steps_per_epoch = max(1, (len(train_idx) + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    sched_big = torch.optim.lr_scheduler.CosineAnnealingLR(opt_big, T_max=total_steps, eta_min=lr * 0.05)
    sched_small = torch.optim.lr_scheduler.CosineAnnealingLR(opt_small, T_max=total_steps, eta_min=lr * 0.05)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_qb = float("inf")
    best_small = float("inf")
    best_epoch = 0
    best_small_epoch = 0
    best_big_sd: dict[str, torch.Tensor] | None = None
    best_small_sd: dict[str, torch.Tensor] | None = None

    with ThreadPoolExecutor(max_workers=2) as executor:
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            big.train()
            small.train()
            ep_perm = train_idx[rng.permutation(len(train_idx))]
            running = {"wdl": 0.0, "exp": 0.0, "cliff": 0.0, "mirage": 0.0, "pol": 0.0, "small": 0.0}
            n_batches = 0

            for cpu_batch in _iter_prefetched_batches(ds, ep_perm, batch_size, executor):
                batch = _to_device_batch(cpu_batch, device)
                w = batch["weight"]
                quiet_mask = (batch["quiet_from"] >= 0) & (batch["quiet_to"] >= 0)

                # Big Net step
                opt_big.zero_grad(set_to_none=True)
                out = big(
                    batch["big_stm"], batch["offsets"],
                    batch["big_nstm"], batch["offsets"],
                    batch["out_bucket"],
                    compute_policy=True,
                )

                pred_exp = out["wdl_probs"][:, 0] + 0.5 * out["wdl_probs"][:, 1]
                tgt_exp = batch["wdl"][:, 0] + 0.5 * batch["wdl"][:, 1]
                log_probs = F.log_softmax(out["wdl_logits"], dim=-1)

                if quiet_mask.any():
                    wq = w[quiet_mask]
                    wq_mean = wq.mean().clamp(min=1e-3)
                    loss_exp = (((pred_exp[quiet_mask] - tgt_exp[quiet_mask]) ** 2) * wq).mean() / wq_mean
                    loss_wdl = (-(batch["wdl"][quiet_mask] * log_probs[quiet_mask]).sum(dim=-1) * wq).mean() / wq_mean
                else:
                    loss_exp = torch.zeros((), device=device)
                    loss_wdl = torch.zeros((), device=device)

                cliff_mask = batch["sigma_cliff"] >= 0.0
                if cliff_mask.any():
                    c_pred = out["sigma_cliff_cp"][cliff_mask] / 600.0
                    c_tgt = batch["sigma_cliff"][cliff_mask] / 600.0
                    wc = w[cliff_mask]
                    loss_cliff = (F.smooth_l1_loss(c_pred, c_tgt, reduction="none") * wc).mean() / wc.mean().clamp(min=1e-3)
                else:
                    loss_cliff = torch.zeros((), device=device)

                mir_mask = batch["delta_mirage"] < 32000.0
                if mir_mask.any():
                    m_pred = out["delta_mirage_cp"][mir_mask] / 400.0
                    m_tgt = batch["delta_mirage"][mir_mask] / 400.0
                    wm = w[mir_mask]
                    loss_mirage = (F.smooth_l1_loss(m_pred, m_tgt, reduction="none") * wm).mean() / wm.mean().clamp(min=1e-3)
                else:
                    loss_mirage = torch.zeros((), device=device)

                if quiet_mask.any():
                    lf = F.cross_entropy(out["from_logits"][quiet_mask], batch["quiet_from"][quiet_mask], reduction="none")
                    lt = F.cross_entropy(out["to_logits"][quiet_mask], batch["quiet_to"][quiet_mask], reduction="none")
                    loss_pol = 0.5 * ((lf + lt) * wq).mean() / wq_mean
                else:
                    loss_pol = torch.zeros((), device=device)

                total_big_loss = 12.0 * loss_exp + 0.5 * loss_wdl + 0.15 * loss_cliff + 0.20 * loss_mirage + 0.06 * loss_pol
                total_big_loss.backward()
                torch.nn.utils.clip_grad_norm_(big.parameters(), 2.0)
                opt_big.step()
                sched_big.step()
                big.clamp_qat_()

                # Small Net step (distilled on quiet positions from target + BigNet expected score)
                if quiet_mask.any():
                    opt_small.zero_grad(set_to_none=True)
                    s_pred = small(
                        batch["small_stm"], batch["offsets"],
                        batch["small_nstm"], batch["offsets"],
                        batch["out_bucket"],
                    )
                    s_exp = torch.sigmoid(s_pred[quiet_mask] / 400.0)
                    with torch.no_grad():
                        s_tgt_exp = 0.55 * tgt_exp[quiet_mask] + 0.45 * pred_exp[quiet_mask].detach()
                    loss_small = 12.0 * (((s_exp - s_tgt_exp) ** 2) * wq).mean() / wq_mean
                    loss_small.backward()
                    torch.nn.utils.clip_grad_norm_(small.parameters(), 2.0)
                    opt_small.step()
                    small.clamp_qat_()
                else:
                    loss_small = torch.zeros((), device=device)
                sched_small.step()

                running["wdl"] += float(loss_wdl.item())
                running["exp"] += float(loss_exp.item())
                running["cliff"] += float(loss_cliff.item())
                running["mirage"] += float(loss_mirage.item())
                running["pol"] += float(loss_pol.item())
                running["small"] += float(loss_small.item())
                n_batches += 1

            # Validation
            big.eval()
            small.eval()
            val_v_mae = 0.0
            val_s_mae = 0.0
            val_qb_mae = 0.0
            qb_cnt = 0
            val_c_mae = 0.0
            val_m_mae = 0.0
            c_cnt = 0
            m_cnt = 0
            with torch.no_grad():
                for cpu_batch in _iter_prefetched_batches(ds, val_idx, batch_size, executor):
                    batch = _to_device_batch(cpu_batch, device)
                    out = big(
                        batch["big_stm"], batch["offsets"],
                        batch["big_nstm"], batch["offsets"],
                        batch["out_bucket"],
                        compute_policy=False,
                    )
                    s_pred = small(
                        batch["small_stm"], batch["offsets"],
                        batch["small_nstm"], batch["offsets"],
                        batch["out_bucket"],
                    )
                    abs_v = (out["v_true_cp"] - batch["v_true"]).abs()
                    val_v_mae += float(abs_v.sum().item())
                    val_s_mae += float((s_pred - batch["v_true"]).abs().sum().item())
                    qbm = (batch["quiet_from"] >= 0) & (batch["v_true"].abs() <= 400.0)
                    if qbm.any():
                        val_qb_mae += float(abs_v[qbm].sum().item())
                        qb_cnt += int(qbm.sum().item())
                    cm = batch["sigma_cliff"] >= 0.0
                    if cm.any():
                        val_c_mae += float((out["sigma_cliff_cp"][cm] - batch["sigma_cliff"][cm]).abs().sum().item())
                        c_cnt += int(cm.sum().item())
                    mm = batch["delta_mirage"] < 32000.0
                    if mm.any():
                        val_m_mae += float((out["delta_mirage_cp"][mm] - batch["delta_mirage"][mm]).abs().sum().item())
                        m_cnt += int(mm.sum().item())

            dt = time.perf_counter() - t0
            row = {
                "epoch": ep,
                "time_s": round(dt, 2),
                "train_exp": round(running["exp"] / n_batches, 5),
                "train_wdl": round(running["wdl"] / n_batches, 4),
                "train_pol": round(running["pol"] / n_batches, 4),
                "val_v_mae_cp": round(val_v_mae / len(val_idx), 2),
                "val_quiet_bal_mae_cp": round(val_qb_mae / max(1, qb_cnt), 2),
                "val_small_mae_cp": round(val_s_mae / len(val_idx), 2),
                "val_cliff_mae_cp": round(val_c_mae / max(1, c_cnt), 2),
                "val_mirage_mae_cp": round(val_m_mae / max(1, m_cnt), 2),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if row["val_quiet_bal_mae_cp"] < best_qb:
                best_qb = row["val_quiet_bal_mae_cp"]
                best_epoch = ep
                best_big_sd = {k: v.detach().cpu().clone() for k, v in big.state_dict().items()}
            if row["val_small_mae_cp"] < best_small:
                best_small = row["val_small_mae_cp"]
                best_small_epoch = ep
                best_small_sd = {k: v.detach().cpu().clone() for k, v in small.state_dict().items()}

    big = big.cpu()
    small = small.cpu()
    if best_big_sd is not None:
        big.load_state_dict(copy.deepcopy(best_big_sd))
    if best_small_sd is not None:
        small.load_state_dict(copy.deepcopy(best_small_sd))

    ckpt_path = out_path / "checkpoint.pt"
    torch.save(
        {
            "big": big.state_dict(),
            "small": small.state_dict(),
            "history": history,
            "best_epoch": best_epoch,
            "best_small_epoch": best_small_epoch,
        },
        ckpt_path,
    )

    bin_path = out_path / "catfish-net.bin"
    export_cfsh_v1(small, big, bin_path)
    parity = verify_cython_parity(small, big, bin_path)
    summary = {
        "device": str(device),
        "total_positions": n_total,
        "train_positions": len(train_idx),
        "val_positions": len(val_idx),
        "best_epoch": best_epoch,
        "best_small_epoch": best_small_epoch,
        "best_val_quiet_bal_mae_cp": best_qb,
        "best_val_small_mae_cp": best_small,
        "history": history,
        "bin_path": str(bin_path),
        "bin_bytes": bin_path.stat().st_size,
        "parity": {k: round(v, 5) if not math.isnan(v) else v for k, v in parity.items()},
    }
    (out_path / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Catfish Dual-NNUE models on CUDA")
    parser.add_argument("--shards", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--init-ckpt", default=None)
    args = parser.parse_args()
    res = train_models(
        shard_roots=args.shards,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        init_ckpt=args.init_ckpt,
    )
    print(json.dumps(res["parity"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
