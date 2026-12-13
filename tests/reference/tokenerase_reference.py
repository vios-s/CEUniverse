# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for TokenErase slider loss & MRSA self-attention mixing."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def reference_mrsa_mix(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, style_fidelity: float) -> torch.Tensor:
    b_total = q.shape[0] // num_heads
    n_tok = q.shape[1]
    d = q.shape[2]
    qh = q.view(b_total, num_heads, n_tok, d).transpose(0, 1).reshape(num_heads, b_total * n_tok, d)
    kh = k.view(b_total, num_heads, n_tok, d).transpose(0, 1).reshape(num_heads, b_total * n_tok, d)
    vh = v.view(b_total, num_heads, n_tok, d).transpose(0, 1).reshape(num_heads, b_total * n_tok, d)
    scale = 1.0 / math.sqrt(d)
    q0 = qh[:, :n_tok, :]
    sim_all = torch.matmul(q0, kh.transpose(-2, -1)) * scale
    sim_self = torch.matmul(q0, kh[:, :n_tok, :].transpose(-2, -1)) * scale
    out_mrsa = torch.matmul(sim_all.softmax(-1), vh)
    out_orig = torch.matmul(sim_self.softmax(-1), vh[:, :n_tok, :])
    m0 = (1.0 - style_fidelity) * out_mrsa + style_fidelity * out_orig
    sim_rest = torch.matmul(qh[:, n_tok:, :], kh[:, n_tok:, :].transpose(-2, -1)) * scale
    out_rest = torch.matmul(sim_rest.softmax(-1), vh[:, n_tok:, :])
    cat = torch.cat([m0, out_rest], dim=1)
    return (
        cat.view(num_heads, b_total, n_tok, d)
        .permute(1, 2, 0, 3)
        .contiguous()
        .reshape(b_total, n_tok, num_heads * d)
    )


def reference_tokenerase_loss(
    target_pred: torch.Tensor,
    pos_pred: torch.Tensor,
    neu_pred: torch.Tensor,
    scale: float,
    coco_l: torch.Tensor | None = None,
    coco_o: torch.Tensor | None = None,
    reg_w: float = 1.0,
) -> torch.Tensor:
    main = F.mse_loss(target_pred.float(), (neu_pred.float() - scale * (pos_pred.float() - neu_pred.float())).detach())
    reg = F.mse_loss(coco_l.float(), coco_o.float().detach()) if (coco_l is not None and coco_o is not None) else 0.0
    return main + reg_w * reg
