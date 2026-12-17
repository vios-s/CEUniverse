# MIT License — Copyright (c) 2026 CEUniverse authors
"""RASteer (Retain-Aware Activation Steering for Concept Erasure in Diffusion Models), Wu et al., arXiv:2610.01969.

Ported from github.com/yongliang-wu/RASteer @b7c9059: ``core/controller.py``
(``CrossAttentionOutputSteering._discriminative_direction`` and the retain branch of ``__init__``),
``examples/i2p_coco_protocol.sh`` and ``examples/table3_protocol.sh`` (retain sets, prompt modes, strengths). Prompt pairs,
per-step vector estimation and the steering hooks are CASteer's and are reused from ``ceu.methods.casteer``. The
repository states no licence (no licence file, none in the README). Permission from the authors is pending.

No weight is edited. Steering vectors are estimated as in CASteer, one per cross-attention layer and denoising step, for
every erased and every preserved concept. At each layer and step, the erasure direction f loses the fraction
lambda = 1 - ||U^T f||^2 of its component in the span U of the retain vectors (ROS + OAC, Eq. 3-5), is renormalised,
and replaces f in CASteer's clipped steering (Eq. 4).
"""
from __future__ import annotations

import logging
import time
from typing import Any, Literal

import torch

from ceu.backbones.base import Backbone
from ceu.methods import casteer
from ceu.methods.casteer import attach, remove_hooks  # noqa: F401  (reload uses this module's attach)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": False}  # upstream prompts take no anchor
EPS = 1e-6


class HParams(casteer.HParams):
    """Paper settings for SD 1.4 (README table): strength 2, clipping, per-step vectors, overlap-adaptive calibration."""

    retain_mode: Literal["auto_layer", "fixed"] = "auto_layer"  # fixed: lambda = 1, the paper's "w/o OAC"


def discriminative_direction(f: torch.Tensor, retain: torch.Tensor, mode: str = "auto_layer") -> torch.Tensor:
    """``_discriminative_direction`` for one layer and step: ``f`` is (H,), ``retain`` is (k, H). Returns a unit (H,)."""
    fhat = f.float() / f.float().norm().clamp(min=EPS)
    u, s, _ = torch.linalg.svd(retain.float().t(), full_matrices=False)
    u = u[:, s > s.max() * 1e-6]
    c = u.t() @ fhat
    lam = 1.0 - (c**2).sum().clamp(0.0, 1.0) if mode == "auto_layer" else 1.0
    d = fhat - u @ (lam * c)
    n = d.norm()
    return torch.zeros_like(fhat) if n < EPS else d / n


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = hp.model_dump(exclude={"retain_mode"})
    erase = casteer.run(backbone, spec, casteer.HParams(**base), logger)
    tensors = erase["hook_tensors"]
    if spec.preserve:
        # Upstream's protocols estimate retain vectors with the erased concept's mode, and with "concrete" next to
        # nudity ("a person", "a dog", ...).
        mode = "concrete" if hp.mode == "human-related" else hp.mode
        retain_spec = spec.model_copy(update={"erase": list(spec.preserve)})
        kept = casteer.run(backbone, retain_spec, casteer.HParams(**{**base, "mode": mode}), logger)["hook_tensors"]
        assert torch.equal(kept["t"], tensors["t"])
        for key in [k for k in tensors if k.startswith("sv.")]:
            i = key.rsplit(".", 1)[1]
            r = torch.stack([kept[f"sv.{j}.{i}"] for j in range(len(spec.preserve))], dim=1)  # (steps, k, H)
            tensors[key] = torch.stack([discriminative_direction(f, rs, hp.retain_mode) for f, rs in zip(tensors[key], r)])
    else:
        logger.warning("RASteer: no preserve concepts given, so this is CASteer with per-step vectors")
    attach(backbone, erase["hook_config"], tensors)
    metrics = {**erase["metrics"], "n_retain": len(spec.preserve), "wall_s": time.perf_counter() - t0}
    return {"edited": [], "hook_config": erase["hook_config"], "hook_tensors": tensors, "metrics": metrics}
