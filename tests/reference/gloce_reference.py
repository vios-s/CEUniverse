# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for GLoCE selector & output-space projection."""
from __future__ import annotations

import torch
import torch.nn as nn


def reference_gloce_forward(
    org_module: nn.Linear,
    x: torch.Tensor,
    select_weight: torch.Tensor,
    select_mean_diff: torch.Tensor,
    imp_center: torch.Tensor,
    imp_slope: torch.Tensor,
    lora_update: torch.Tensor,
    lora_degen: torch.Tensor,
    bias: torch.Tensor,
    debias: torch.Tensor,
    *,
    eta: float = 1.0,
) -> torch.Tensor:
    y = org_module(x)
    x_diff = y.unsqueeze(1) - select_mean_diff.unsqueeze(0).unsqueeze(2)
    x_norm = x_diff / x_diff.norm(dim=3, keepdim=True).clamp_min(1e-12)
    cont = torch.einsum("ndr,bntd->bntr", select_weight, x_norm) ** 2
    s_raw = torch.sigmoid(imp_slope.unsqueeze(0).unsqueeze(-1) * (cont.sum(dim=-1) - imp_center.unsqueeze(0).unsqueeze(-1)))
    sel_scale, sel_idx = s_raw.max(dim=1, keepdim=True)
    x_db = y - debias.squeeze(0)[sel_idx.squeeze(1)]
    upd = lora_update[sel_idx.squeeze(1)]
    deg = lora_degen[sel_idx.squeeze(1)]
    mod = torch.einsum("btdh,btd->bth", upd, x_db)
    deg_up = torch.einsum("btdh,bth->btd", deg, mod)
    out_mod = eta * (bias.squeeze(0)[sel_idx.squeeze(1)] + deg_up)
    gate = sel_scale.permute(0, 2, 1)
    return (1.0 - gate) * y + gate * out_mod
