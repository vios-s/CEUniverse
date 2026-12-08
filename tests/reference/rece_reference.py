# MIT License — Copyright (c) 2026 CEUniverse authors
# Transcribed from CharlesGong12/RECE (Apache-2.0):
# - train.py
# - utils/embedding_calculation/close_form_emb.py::close_form_emb_regzero
# - erase_methods/uce.py::edit_model_adversarial
# strictly as a per-token test oracle.
"""Per-token reference loop oracle for RECE iterative closed-form editing."""
from __future__ import annotations

from typing import Any

import torch


@torch.no_grad()
def rece_reference_edit(
    backbone: Any,
    w0_base: list[torch.Tensor],
    erase: list[str],
    anchors: list[str],
    retain_texts: list[str],
    *,
    epochs: int = 3,
    regular_scale: float = 0.1,
    lamb: float = 0.1,
    erase_scale: float = 1.0,
    preserve_scale: float = 0.1,
    with_to_k: bool = True,
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    """Literal transcription of close_form_emb_regzero + edit_model_adversarial with torch.inverse."""
    ca = backbone.cross_attn_layers()
    id_to_name = {id(m): n for n, m in backbone.unet.named_modules()}
    mats = [l.to_v for l in ca] + ([l.to_k for l in ca] if with_to_k else [])

    # Encode full 77-token embeddings without slicing (matching train.py / close_form_emb_regzero)
    erase_embs = [
        backbone.encode([t], grad=False).tokens[0].to(dtype) for t in erase
    ]
    new_embs = [
        backbone.encode([t], grad=False).tokens[0].to(dtype) for t in anchors
    ]
    retain_embs = [
        backbone.encode([t], grad=False).tokens[0].to(dtype) for t in retain_texts
    ]

    cur_weights = [p.weight.detach().clone().to(dtype) for p in mats]
    base_weights = [w.detach().clone().to(dtype) for w in w0_base]

    for _epoch in range(epochs):
        d_in = base_weights[0].shape[1]
        device = base_weights[0].device
        mat1_emb = regular_scale * torch.eye(d_in, dtype=dtype, device=device)
        mat2_emb = torch.zeros((d_in, d_in), dtype=dtype, device=device)
        for W_cur, W_base in zip(cur_weights, base_weights):
            mat1_emb = mat1_emb + (W_cur.T @ W_cur)
            mat2_emb = mat2_emb + (W_cur.T @ W_base)
        coef = torch.inverse(mat1_emb) @ mat2_emb
        adv_embs = [c_emb @ coef.T for c_emb in erase_embs]

        next_weights: list[torch.Tensor] = []
        for W_cur in cur_weights:
            mat1 = lamb * W_cur
            mat2 = lamb * torch.eye(W_cur.shape[1], dtype=dtype, device=W_cur.device)
            for adv, new_emb in zip(adv_embs, new_embs):
                vals = new_emb @ W_cur.T
                for c, v in zip(adv, vals):
                    mat1 = mat1 + erase_scale * torch.outer(v, c)
                    mat2 = mat2 + erase_scale * torch.outer(c, c)
            for r_emb in retain_embs:
                vals = r_emb @ W_cur.T
                for c, v in zip(r_emb, vals):
                    mat1 = mat1 + preserve_scale * torch.outer(v, c)
                    mat2 = mat2 + preserve_scale * torch.outer(c, c)
            W_new = mat1 @ torch.inverse(mat2)
            next_weights.append(W_new)
        cur_weights = next_weights

    return {f"unet.{id_to_name[id(proj)]}.weight": w for proj, w in zip(mats, cur_weights)}
