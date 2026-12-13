# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for LocoEdit closed-form ridge solution."""
from __future__ import annotations

import torch


def reference_locoedit_update(
    weight: torch.Tensor,
    key_embeddings: torch.Tensor,
    value_embeddings: torch.Tensor,
    reg_key: float = 1.0,
) -> torch.Tensor:
    """Reference equation matching ``train_locogen.py:39-52`` in float64."""
    w = weight.detach().to(torch.float64)
    k = key_embeddings.to(torch.float64)
    v = value_embeddings.to(torch.float64)
    id_mat = reg_key * torch.eye(w.shape[1], device=w.device, dtype=torch.float64)
    mat1 = torch.linalg.inv(k.T @ k + id_mat)
    mat2 = k.T @ (v @ w.T) + reg_key * w.T
    return (mat1 @ mat2).T
