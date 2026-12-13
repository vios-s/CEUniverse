# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for EraseAnything FLUX rectified-flow & attention losses."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_eraseanything_loss(
    v_student: torch.Tensor,
    v_anchor: torch.Tensor,
    v_erase: torch.Tensor,
    attn_probs_list: list[torch.Tensor],
    token_mask: torch.Tensor,
    *,
    eta: float = 1.0,
    attn_w: float = 0.1,
    v_pres_s: torch.Tensor | None = None,
    v_pres_t: torch.Tensor | None = None,
    pres_w: float = 0.5,
) -> torch.Tensor:
    target = v_anchor.float() - eta * (v_erase.float() - v_anchor.float())
    l_flow = F.mse_loss(v_student.float(), target.detach())

    mask = token_mask.float().clone()
    for i in range(mask.shape[0]):
        cnt = int(mask[i].sum().item())
        if cnt > 1:
            mask[i, cnt - 1] = 0.0

    l_attn = torch.tensor(0.0, device=v_student.device, dtype=torch.float32)
    for probs in attn_probs_list:
        m = mask.view(probs.shape[0], 1, 1, probs.shape[3])
        denom = (m.sum() * probs.shape[1] * probs.shape[2]).clamp_min(1.0)
        l_attn = l_attn + ((probs * m).pow(2).sum() / denom)
    l_attn = l_attn / float(max(1, len(attn_probs_list)))

    if v_pres_s is not None and v_pres_t is not None:
        l_pres = F.mse_loss(v_pres_s.float(), v_pres_t.float().detach())
    else:
        l_pres = torch.zeros_like(l_flow)
    return l_flow + attn_w * l_attn + pres_w * l_pres
