# Non-commercial mathematical test oracle for MACE Stage-1 CFR (S-Lab-1.0 Non-Commercial).
# For research/test verification only; see src/ceu/methods_nc/LICENSE-NONCOMMERCIAL.md.
"""Independent float32/float64 MACE Stage-1 CFR oracle matching MACE/src/cfr_utils.py."""
from __future__ import annotations

import torch


def reference_mace_cfr_layer(
    w_orig: torch.Tensor,
    old_contexts: list[torch.Tensor],
    target_values: list[torch.Tensor],
    *,
    lamb: float = 0.5,
    preserve_scale: float = 1.0,
    mat1_cache: torch.Tensor | None = None,
    mat2_cache: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Reference equation matching MACE/src/cfr_utils.py lines 164-202."""
    w_f = w_orig.detach().to(dtype)
    mat1 = lamb * w_f
    mat2 = lamb * torch.eye(w_f.shape[1], device=w_f.device, dtype=dtype)

    tot1 = torch.zeros_like(w_f)
    tot2 = torch.zeros_like(mat2)
    for c, v in zip(old_contexts, target_values):
        c_f = c.to(dtype)
        v_f = v.to(dtype)
        tot1 = tot1 + (v_f.T @ c_f)
        tot2 = tot2 + (c_f.T @ c_f)

    if mat1_cache is not None and mat2_cache is not None:
        tot1 = tot1 + preserve_scale * mat1_cache.to(dtype)
        tot2 = tot2 + preserve_scale * mat2_cache.to(dtype)

    tot1 = tot1 + mat1
    tot2 = tot2 + mat2
    return (tot1 @ torch.inverse(tot2)).to(w_orig.dtype)
