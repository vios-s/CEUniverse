# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for AdaVD orthogonal complement decomposition."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_single_ortho_decomp(
    target_value: torch.Tensor,  # [H, L, Dh]
    pro_record: torch.Tensor,  # [H, L, Dh]
    sigmoid_setting: tuple[float, float, float] | None = (100.0, 0.93, 2.0),
) -> torch.Tensor:
    """Reference computation of AdaVD single-concept orthogonal value projection."""
    heads, seq_len, head_dim = target_value.shape
    tar_flat = target_value.permute(1, 0, 2).reshape(seq_len, heads * head_dim)
    pro_flat = pro_record.permute(1, 0, 2).reshape(seq_len, heads * head_dim)
    dot1 = (tar_flat * pro_flat).sum(dim=-1)
    dot2 = (tar_flat * tar_flat).sum(dim=-1)
    cos_sim = F.cosine_similarity(tar_flat, pro_flat, dim=-1)
    if sigmoid_setting is not None:
        a, b, c = sigmoid_setting
        cos_sim = c / (1.0 + torch.exp(-a * (cos_sim - b)))
    weight = torch.nan_to_num(cos_sim * (dot1 / dot2), nan=0.0)
    weight[0].fill_(0.0)
    era = weight.unsqueeze(0).unsqueeze(-1) * tar_flat.view(seq_len, heads, head_dim).permute(1, 0, 2)
    return era
