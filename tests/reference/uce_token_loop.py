# MIT License — Copyright (c) 2026 CEUniverse authors
# Transcribed from reference/scripts/uce_rebuild.py::selftest::reference
# (author: Yuyang, MIT) and reference/outputs/external/erase-eval/train_methods/train_uce.py
# (fmp453/erase-eval@37426f4, no LICENSE file) strictly as a float64 per-token test oracle.
"""Per-token reference loop oracle for UCE closed-form editing."""
from __future__ import annotations

from typing import Any

import torch


@torch.no_grad()
def uce_token_loop_edit(
    backbone: Any,
    erase: list[str],
    anchors: list[str],
    preserve: list[str],
    *,
    erase_scale: float = 1.0,
    preserve_scale: float = 0.1,
    lamb: float = 0.5,
    with_to_k: bool = True,
) -> dict[str, torch.Tensor]:
    """Literal per-token outer-product transcription returning float64 target weights keyed by module name."""
    ca = backbone.cross_attn_layers()
    id_to_name = {id(m): n for n, m in backbone.unet.named_modules()}
    mats = [l.to_v for l in ca] + ([l.to_k for l in ca] if with_to_k else [])

    # Pre-slice per-pair contexts using the exact erase-eval slicing rule
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for old_t, new_t in zip(erase, anchors):
        cond = backbone.encode([old_t, new_t], grad=False)
        i_old = int(cond.mask[0].sum().item()) - 2
        i_new = int(cond.mask[1].sum().item()) - 2
        far = max(i_old, i_new)
        n = len(cond.tokens[0])
        old_sl = cond.tokens[0][i_old : n - max(0, far - i_old)].to(torch.float64)
        new_sl = cond.tokens[1][i_new : n - max(0, far - i_new)].to(torch.float64)
        pairs.append((old_sl, new_sl))

    preserve_embs = [backbone.encode([t], grad=False).tokens[0].to(torch.float64) for t in preserve]

    out: dict[str, torch.Tensor] = {}
    for proj in mats:
        W0 = proj.weight.detach().clone().to(torch.float64)
        m1 = lamb * W0
        m2 = lamb * torch.eye(W0.shape[1], dtype=torch.float64, device=W0.device)
        for ctx, new_emb in pairs:
            vals = new_emb @ W0.T
            for c, v in zip(ctx, vals):
                m1 += erase_scale * torch.outer(v, c)
                m2 += erase_scale * torch.outer(c, c)
        for ctx in preserve_embs:
            for c in ctx:
                m1 += preserve_scale * torch.outer(W0 @ c, c)
                m2 += preserve_scale * torch.outer(c, c)
        W_new = m1 @ torch.inverse(m2)
        out[f"unet.{id_to_name[id(proj)]}.weight"] = W_new
    return out
