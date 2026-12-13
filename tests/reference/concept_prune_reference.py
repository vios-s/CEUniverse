# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone ConceptPrune Wanda mask reference oracle."""
from __future__ import annotations

import torch


def reference_wanda_prune_mask(
    weight: torch.Tensor,
    target_act_norms: list[torch.Tensor],
    base_act_norms: list[torch.Tensor],
    *,
    skill_ratio: float = 0.01,
    select_steps: int = 5,
) -> torch.Tensor:
    """Loop-explicit Wanda skilled neuron selection across timesteps."""
    w_abs = weight.detach().abs().float()
    step_masks: list[torch.Tensor] = []
    k = max(1, min(w_abs.numel(), int(round(skill_ratio * w_abs.numel()))))
    for a_t, a_b in zip(target_act_norms, base_act_norms):
        s_t = w_abs * a_t.float().unsqueeze(0)
        s_b = w_abs * a_b.float().unsqueeze(0)
        diff = torch.clamp(s_t - s_b, min=0.0)
        mask = torch.zeros_like(w_abs, dtype=torch.bool)
        if (diff > 0).any():
            vals, idx = torch.topk(diff.reshape(-1), k=k)
            pos = idx[vals > 0]
            flat = mask.reshape(-1)
            flat[pos] = True
            mask = flat.view_as(w_abs)
        step_masks.append(mask.int())
    summed = torch.stack(step_masks, dim=0).sum(dim=0)
    return summed >= min(select_steps, len(target_act_norms))
