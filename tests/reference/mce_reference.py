# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for MCE Hard-Concrete gate & binarization."""
from __future__ import annotations

import torch


def reference_binarize_global(lambs: list[torch.Tensor], keep_ratio: float) -> list[torch.Tensor]:
    all_v = torch.cat([x.flatten() for x in lambs])
    k = max(1, min(all_v.numel(), int(all_v.numel() * keep_ratio)))
    _, idx = torch.sort(all_v, descending=True, stable=True)
    gm = torch.zeros_like(all_v)
    gm[idx[:k]] = 1.0
    out, p = [], 0
    for x in lambs:
        n = x.numel()
        out.append(gm[p : p + n].view_as(x))
        p += n
    return out
