# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone SafetyDPO loss reference oracle."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_safetydpo_loss(
    model_pred: torch.Tensor,
    ref_pred: torch.Tensor,
    target_noise: torch.Tensor,
    *,
    beta_dpo: float = 2500.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct transcription of ``SafetyDPO/train.py`` lines 1178-1198."""
    model_losses = (model_pred - target_noise).pow(2).mean(dim=[1, 2, 3])
    mw, ml = model_losses.chunk(2)
    model_diff = mw - ml

    with torch.no_grad():
        ref_losses = (ref_pred - target_noise).pow(2).mean(dim=[1, 2, 3])
        rw, rl = ref_losses.chunk(2)
        ref_diff = rw - rl

    inside_term = -0.5 * beta_dpo * (model_diff - ref_diff)
    acc = (inside_term > 0).float().mean()
    loss = -F.logsigmoid(inside_term).mean()
    return loss, acc
