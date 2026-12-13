# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone Semantic Surgery reference oracle."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_semantic_surgery_edit(
    hidden: torch.Tensor,
    d_concepts: torch.Tensor,
    u_concepts: torch.Tensor,
    *,
    eos_indices: torch.Tensor | None = None,
    beta: float = -0.35,
    gamma: float = 0.05,
    alpha_threshold: float = 0.3,
    lambda_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Loop-based reference computing presence gates and edited text embeddings."""
    bsz = int(hidden.shape[0])
    n_concepts = int(d_concepts.shape[0])
    out = hidden.clone()
    alphas = torch.zeros((bsz, n_concepts), dtype=torch.float32, device=hidden.device)
    for b in range(bsz):
        pos = int(eos_indices[b].item()) if eos_indices is not None else -1
        h_eos = hidden[b, pos, :].float()
        for c in range(n_concepts):
            u_c = u_concepts[c].to(device=hidden.device, dtype=torch.float32)
            sim = F.cosine_similarity(h_eos.unsqueeze(0), u_c.unsqueeze(0), dim=-1).squeeze(0)
            a = torch.sigmoid((sim + beta) / gamma)
            if float(a.item()) < alpha_threshold:
                a = torch.zeros_like(a)
            alphas[b, c] = a
            out[b] = out[b] - (lambda_weight * a).to(dtype=hidden.dtype) * d_concepts[c].to(
                device=hidden.device, dtype=hidden.dtype
            )
    return out, alphas
