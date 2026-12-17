# MIT License — Copyright (c) 2026 CEUniverse authors
"""Mask rule as in ruchikachavhan/concept-prune @72927d9: wanda/wanda.py:181-203 and wanda/save_union_over_time.py:96-105."""
from __future__ import annotations

import torch


def reference_wanda_prune_mask(
    weight: torch.Tensor,
    target_act_norms: list[torch.Tensor],
    base_act_norms: list[torch.Tensor],
    *,
    skill_ratio: float,
    select_ratio: float = 0.0,
) -> torch.Tensor:
    """Sort each row of the concept score, keep the top share, require concept > base, then count over the steps."""
    total = torch.zeros_like(weight)
    for norm_t, norm_b in zip(target_act_norms, base_act_norms):
        metric_base = weight.abs() * norm_b
        metric_target = weight.abs() * norm_t
        _, order = torch.sort(metric_target, dim=1, descending=True)
        top = torch.zeros_like(weight)
        top.scatter_(1, order[:, : int(skill_ratio * weight.shape[1])], 1)
        total += (metric_target > metric_base) * top
    return total > select_ratio * len(target_act_norms)
