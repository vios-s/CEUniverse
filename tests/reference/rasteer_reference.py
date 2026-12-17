# MIT License — Copyright (c) 2026 CEUniverse authors
"""Retyped from yongliang-wu/RASteer @b7c9059 (no licence stated): the retain branch of
``CrossAttentionOutputSteering.__init__`` and ``_discriminative_direction`` in core/controller.py."""
from __future__ import annotations

from collections import defaultdict

import torch

EPS = 1e-6


def discriminative_direction(f, retain_vecs, mode="fixed"):
    fv = f.reshape(-1).float()
    fhat = fv / fv.norm().clamp(min=EPS)
    R = torch.cat([r.reshape(1, -1) for r in retain_vecs], dim=0).float()
    U, S, _ = torch.linalg.svd(R.t(), full_matrices=False)
    keep = S > (S.max() * 1e-6)
    U, S = U[:, keep], S[keep]
    c = U.t() @ fhat
    if mode == "auto_layer":
        o = (c**2).sum().clamp(0.0, 1.0)
        lam = (1.0 - o) * torch.ones_like(S)
    else:
        lam = torch.ones_like(S)
    d = fhat - U @ (lam * c)
    n = torch.linalg.norm(d)
    d = torch.zeros_like(fv) if n < EPS else d / n
    return d.reshape(1, -1).to(f.dtype)


def steering_directions(source_concepts, retain_concepts, retain_mode):
    """The vector loop of ``CrossAttentionOutputSteering.__init__``: {step: {place: [(1, H)]}} per source concept."""
    out = []
    for source in source_concepts:
        transforms = defaultdict(lambda: defaultdict(list))
        for step in source:
            for place in source[step]:
                for block in range(len(source[step][place])):
                    v = source[step][place][block]
                    v = v.unsqueeze(0) if v.dim() == 1 else v
                    if retain_concepts:
                        rv = [rc[step][place][block].reshape(1, -1) for rc in retain_concepts]
                        v = discriminative_direction(v, rv, retain_mode)
                    transforms[step][place].append(v)
        out.append(transforms)
    return out
