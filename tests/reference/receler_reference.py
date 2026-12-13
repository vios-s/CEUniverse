# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for Receler mask & localized regularization."""
from __future__ import annotations

import torch


def reference_receler_reg(
    eraser_outs: dict[str, torch.Tensor],
    attn_masks: dict[str, torch.Tensor],
) -> torch.Tensor:
    total = torch.tensor(0.0, device=next(iter(eraser_outs.values())).device)
    cnt = 0
    for name, out in eraser_outs.items():
        prefix = name.rsplit(".transformer_blocks", 1)[0]
        if prefix not in attn_masks:
            continue
        cnt += 1
        flip = (~attn_masks[prefix].unsqueeze(1).bool()).float()
        if out.dim() == 3:
            w = flip.shape[2]
            out = out.transpose(1, 2).reshape(out.shape[0], out.shape[2], w, -1)
        total = total + ((out * flip) ** 2).mean(1).sum() / (flip.sum() + 1e-9)
    return total / cnt if cnt > 0 else total
