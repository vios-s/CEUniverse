# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone Mosaic InfoNCE steering loss reference oracle."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_mosaic_steer_loss(
    unlearn_attn: torch.Tensor,
    neg_attn: torch.Tensor,
    irr_attn_lst: list[torch.Tensor],
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Direct transcription of ``Mosaic/target_erasure/utils/infoNCE.py``."""
    u = unlearn_attn.mean(1).unsqueeze(1)
    n = neg_attn.mean(1).unsqueeze(1)
    irr_attn = None
    for item in irr_attn_lst:
        part = item.mean(1).unsqueeze(1)
        irr_attn = part if irr_attn is None else torch.cat([irr_attn, part], dim=1)

    pn_embeds = torch.cat([u, irr_attn], dim=1)
    pn_norm = F.normalize(pn_embeds, p=2, dim=2)
    neg_norm = F.normalize(n, p=2, dim=2)

    logits = torch.einsum("bnc,bmc->bnm", [neg_norm, pn_norm]) / temperature
    nominator = torch.logsumexp(logits[:, :, : n.shape[1]], dim=(1, 2))
    denominator = torch.logsumexp(logits, dim=(1, 2))
    return torch.mean(nominator - denominator)
