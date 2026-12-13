# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for HiRM text-encoder activation steering."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def reference_hirm_step(
    text_encoder: nn.Module,
    input_ids: torch.Tensor,
    target_module: nn.Module,
    control_vec: torch.Tensor,
) -> torch.Tensor:
    """Reference forward hook capturing target out_proj activations and returning MSE loss."""
    cache: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        cache.append(out[0] if isinstance(out, tuple) else out)

    h = target_module.register_forward_hook(_hook)
    try:
        _ = text_encoder(input_ids=input_ids)
        acts = cache[0].float()
        return F.mse_loss(acts, control_vec.expand_as(acts))
    finally:
        h.remove()
