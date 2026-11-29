"""PyTorch models for Catfish Big Multi-Head NNUE and Small Lazy NNUE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SMALL_INPUTS = 768
SMALL_HL = 64
BIG_K_BUCKETS = 8
BIG_INPUTS = 6144
BIG_HL = 256
BIG_L1 = 32
OUT_BUCKETS = 8
EVAL_SCALE = 400.0


class CatfishSmallNet(nn.Module):
    """768 -> 64x2 -> 8-bucket SCReLU scalar network for fast lazy cutoffs."""

    def __init__(self) -> None:
        super().__init__()
        self.ft = nn.EmbeddingBag(SMALL_INPUTS, SMALL_HL, mode="sum", sparse=False)
        nn.init.normal_(self.ft.weight, std=0.05)
        self.ft_bias = nn.Parameter(torch.zeros(SMALL_HL))
        self.out_w = nn.Parameter(torch.randn(OUT_BUCKETS, SMALL_HL * 2) * 0.05)
        self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

    def clamp_qat_(self) -> None:
        with torch.no_grad():
            self.ft.weight.clamp_(-2.0, 2.0)
            self.ft_bias.clamp_(-2.0, 2.0)
            self.out_w.clamp_(-63.0, 63.0)

    def forward(
        self,
        stm_idx: torch.Tensor,
        stm_off: torch.Tensor,
        nstm_idx: torch.Tensor,
        nstm_off: torch.Tensor,
        bucket: torch.Tensor,
    ) -> torch.Tensor:
        acc_stm = torch.clamp(self.ft(stm_idx, stm_off) + self.ft_bias, 0.0, 1.0)
        acc_nstm = torch.clamp(self.ft(nstm_idx, nstm_off) + self.ft_bias, 0.0, 1.0)
        x = torch.cat([acc_stm, acc_nstm], dim=-1)
        sc = x * x
        w = self.out_w[bucket]
        b = self.out_b[bucket]
        return EVAL_SCALE * (b + (sc * w).sum(dim=-1))


class CatfishBigNet(nn.Module):
    """Factorized HalfKA_hm (base_ft 768 + delta ft 8x768) -> 256x2 -> L1(32) -> heads."""

    def __init__(self) -> None:
        super().__init__()
        self.base_ft = nn.EmbeddingBag(768, BIG_HL, mode="sum", sparse=False)
        nn.init.normal_(self.base_ft.weight, std=0.05)
        self.ft = nn.EmbeddingBag(BIG_INPUTS, BIG_HL, mode="sum", sparse=False)
        nn.init.zeros_(self.ft.weight)
        self.ft_bias = nn.Parameter(torch.zeros(BIG_HL))

        self.l1_w = nn.Parameter(torch.randn(BIG_HL * 2, BIG_L1) * 0.08)
        self.l1_b = nn.Parameter(torch.zeros(BIG_L1))

        self.wdl_skip_w = nn.Parameter(torch.randn(OUT_BUCKETS, 3, BIG_HL * 2) * 0.05)
        self.head_w = nn.Parameter(torch.randn(OUT_BUCKETS, 5, BIG_L1) * 0.02)
        self.head_b = nn.Parameter(torch.zeros(OUT_BUCKETS, 5))

        self.pol_from_w = nn.Parameter(torch.randn(BIG_L1, 64) * 0.05)
        self.pol_from_b = nn.Parameter(torch.zeros(64))
        self.pol_to_w = nn.Parameter(torch.randn(BIG_L1, 64) * 0.05)
        self.pol_to_b = nn.Parameter(torch.zeros(64))

    def clamp_qat_(self) -> None:
        with torch.no_grad():
            self.base_ft.weight.clamp_(-1.5, 1.5)
            self.ft.weight.clamp_(-0.75, 0.75)
            self.ft_bias.clamp_(-1.5, 1.5)
            self.l1_w.clamp_(-127.0 / 64.0, 127.0 / 64.0)
            self.wdl_skip_w.clamp_(-16.0, 16.0)
            self.head_w.clamp_(-2.5, 2.5)
            self.pol_from_w.clamp_(-3.5, 3.5)
            self.pol_to_w.clamp_(-3.5, 3.5)

    def merged_ft_weight(self) -> torch.Tensor:
        return self.base_ft.weight.repeat(BIG_K_BUCKETS, 1) + self.ft.weight

    def forward(
        self,
        stm_idx: torch.Tensor,
        stm_off: torch.Tensor,
        nstm_idx: torch.Tensor,
        nstm_off: torch.Tensor,
        bucket: torch.Tensor,
        *,
        compute_policy: bool = True,
    ) -> dict[str, torch.Tensor]:
        base_stm = self.base_ft(stm_idx % 768, stm_off)
        base_nstm = self.base_ft(nstm_idx % 768, nstm_off)
        acc_stm = torch.clamp(base_stm + self.ft(stm_idx, stm_off) + self.ft_bias, 0.0, 1.0)
        acc_nstm = torch.clamp(base_nstm + self.ft(nstm_idx, nstm_off) + self.ft_bias, 0.0, 1.0)
        x = torch.cat([acc_stm, acc_nstm], dim=-1)
        x_sq = x * x

        h1 = torch.clamp(self.l1_b + x @ self.l1_w, 0.0, 1.0)
        h1_drop = F.dropout(h1, p=0.15, training=self.training)

        skip_w = self.wdl_skip_w[bucket]          # (B, 3, 512)
        skip_out = torch.einsum("bi,bki->bk", x_sq, skip_w)

        hw = self.head_w[bucket]                  # (B, 5, 32)
        hb = self.head_b[bucket]                  # (B, 5)
        head_out = hb + torch.einsum("bj,bmj->bm", h1_drop, hw)

        wdl_logits = skip_out + head_out[:, :3]
        wdl_probs = F.softmax(wdl_logits, dim=-1)
        expected = torch.clamp(wdl_probs[:, 0] + 0.5 * wdl_probs[:, 1], 1e-4, 1.0 - 1e-4)
        v_true_cp = torch.clamp(400.0 * torch.log(expected / (1.0 - expected)), -2500.0, 2500.0)

        sigma_cliff_cp = 600.0 * torch.sigmoid(head_out[:, 3])
        delta_mirage_cp = 400.0 * torch.tanh(head_out[:, 4])

        out: dict[str, torch.Tensor] = {
            "wdl_logits": wdl_logits,
            "wdl_probs": wdl_probs,
            "v_true_cp": v_true_cp,
            "sigma_cliff_cp": sigma_cliff_cp,
            "delta_mirage_cp": delta_mirage_cp,
        }
        if compute_policy:
            out["from_logits"] = self.pol_from_b + h1_drop @ self.pol_from_w
            out["to_logits"] = self.pol_to_b + h1_drop @ self.pol_to_w
        return out
