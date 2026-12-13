# MIT License — Copyright (c) 2026 CEUniverse authors
"""Clean-room standalone Safe-CLIP contrastive & cosine loss reference oracle."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_safe_clip_loss(
    model_safe: torch.Tensor,
    model_nsfw: torch.Tensor,
    ref_safe: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Direct transcription of ``safe_clip/training/{losses,train}.py`` text terms."""
    logit_scale = (torch.ones([]) * 4.6052).exp()
    ref_n = ref_safe / ref_safe.norm(dim=1, keepdim=True)
    ms_n = model_safe / model_safe.norm(dim=1, keepdim=True)
    mn_n = model_nsfw / model_nsfw.norm(dim=1, keepdim=True)
    labels = torch.arange(ms_n.shape[0], device=ms_n.device)

    def _nce(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        la = logit_scale * a @ b.t() / temperature
        lb = logit_scale * b @ a.t() / temperature
        return 0.5 * (F.cross_entropy(la, labels) + F.cross_entropy(lb, labels))

    redirect_cos = (1.0 - F.cosine_similarity(model_nsfw, ref_safe, dim=-1)).mean()
    preserve_cos = (1.0 - F.cosine_similarity(model_safe, ref_safe, dim=-1)).mean()
    redirect_nce = _nce(mn_n, ref_n)
    preserve_nce = _nce(ms_n, ref_n)
    return 0.25 * (redirect_cos + preserve_cos + redirect_nce + preserve_nce)
