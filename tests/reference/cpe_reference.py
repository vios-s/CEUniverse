# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for CPE AttentionGate + gated LoRA residual forward."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def reference_attention_gate(
    x: torch.Tensor,
    w_qs: torch.Tensor,
    w_ks: torch.Tensor,
    scaler: torch.Tensor,
    *,
    use_wk_key_proj: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference single-head Residual Attention Gate."""
    b, t, _d = x.shape
    n = w_qs.shape[0]
    wq = torch.einsum("btd,ndh->bnth", x, w_qs)
    wk = torch.einsum("btd,ndh->bnth", x, w_ks) if use_wk_key_proj else wq
    attn = F.softmax(torch.matmul(wq, wk.transpose(-1, -2)), dim=-1)
    e_agg = torch.einsum("bnst,btd->bnsd", attn, x)
    scale = torch.sigmoid(torch.einsum("ndi,bntd->bnti", scaler, e_agg))
    s_val, s_ind = scale.max(dim=1, keepdim=True)
    one_hot = F.one_hot(s_ind[:, 0, :, 0], num_classes=n).permute(0, 2, 1).unsqueeze(-1).to(x.dtype)
    edit_dir = (s_val * one_hot * e_agg).sum(dim=1)
    return edit_dir, one_hot


def reference_cpe_linear_forward(
    org_module: nn.Linear,
    x: torch.Tensor,
    edit_dir: torch.Tensor,
    one_hot: torch.Tensor,
    lora_down: torch.Tensor,
    lora_up: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    sel_down = torch.einsum("ndh,bnti->btdh", lora_down, one_hot)
    sel_up = torch.einsum("nhd,bnti->bthd", lora_up, one_hot)
    down = torch.einsum("btd,btdh->bth", edit_dir, sel_down)
    up = torch.einsum("bth,bthd->btd", down, sel_up)
    return org_module(x) + up * scale
