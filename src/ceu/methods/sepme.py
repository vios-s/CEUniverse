# MIT License — Copyright (c) 2026 CEUniverse authors
"""SepME / SRS-ME (Separable, Recoverable, and Sustainable Multi-Concept Erasure).

Clean-room reimplementation of SepME (Zhao et al., 2024, ``arXiv:2402.05947``,
``github.com/AdvLearnLab/SRS-ME``) computing an orthogonal nullspace basis ``B_null`` over
retain concept embeddings via float64 SVD (replacing upstream's slow symbolic
``sympy`` nullspace) and optimizing separable weight increments
``Delta W_c = P_c @ B_null`` on UNet cross-attention ``attn2.{to_k,to_v}`` layers.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.methods.salun import _load_or_generate_latents
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching SepME / SRS-ME (``arXiv:2402.05947``)."""

    model_config = ConfigDict(extra="forbid")

    iterations: int = Field(default=1000, ge=1)  # at most, per concept
    lr: float = Field(default=1e-1, gt=0.0)
    basis_scale: float = Field(default=1e-4, gt=0.0)  # the authors scale the basis; with Adam the step is lr * basis_scale
    stop_threshold: float = 1e-4
    reg_beta: float = Field(default=1e-6, ge=0.0)
    svd_tol: float = Field(default=1e-6, gt=0.0)
    num_images: int = Field(default=200, ge=1)  # images of the concept to train on
    image_dir: str | None = None
    sampling_steps: int = Field(default=50, ge=2)
    guidance_scale: float = Field(default=7.5, ge=0.0)


def compute_nullspace_basis(
    retain_tokens: torch.Tensor,
    *,
    svd_tol: float = 1e-6,
) -> torch.Tensor:
    """Compute orthonormal nullspace basis ``B_null`` ``[r_null, D]`` of ``retain_tokens``.

    Returns rows ``Vh[rank:]`` from float64 SVD so ``B_null @ E_ret^T == 0`` to
    numerical precision. If ``rank == D`` on tiny synthetic dimensions, falls back
    to the bottom right singular vectors so optimization remains well-posed.
    """
    mat = retain_tokens.detach().to(torch.float64)
    d_ctx = int(mat.shape[1])
    _u, s, vh = torch.linalg.svd(mat, full_matrices=True)
    if s.numel() == 0 or float(s[0].item()) <= 1e-12:
        return vh
    rank = int((s > float(svd_tol) * s[0]).sum().item())
    if rank < d_ctx:
        return vh[rank:].contiguous()
    fallback_r = max(1, d_ctx // 4)
    return vh[d_ctx - fallback_r :].contiguous()


def compute_sepme_loss(
    eps_s_cond: torch.Tensor,
    eps_s_uncond: torch.Tensor,
    eps_0_cond: torch.Tensor,
    eps_0_uncond: torch.Tensor,
    delta_weights: list[torch.Tensor],
    *,
    reg_beta: float = 1e-6,
) -> torch.Tensor:
    """Compute SepME directional suppression + L1 weight sparsity regularization."""
    dir_loss = torch.mean((eps_s_cond.float() - eps_s_uncond.float()) * (eps_0_cond.float() - eps_0_uncond.float()))
    if delta_weights and reg_beta > 0.0:
        reg_loss = torch.stack([dw.float().abs().sum() for dw in delta_weights]).mean()
    else:
        reg_loss = torch.zeros((), dtype=torch.float32, device=eps_s_cond.device)
    return dir_loss + float(reg_beta) * reg_loss


def _extract_unique_retain_tokens(backbone: Backbone, prompts: list[str]) -> torch.Tensor:
    # All 77 positions: the empty prompt must keep its padding tokens too, or every image changes.
    return backbone.encode(prompts, grad=False).tokens.detach().to(torch.float64).flatten(0, 1)


class _SepMEWrapper:
    """Temporary differentiable low-rank/nullspace weight wrapper for one Linear layer."""

    def __init__(self, mod: nn.Linear, bases: list[torch.Tensor]) -> None:
        self.mod = mod
        self.orig_forward = mod.forward
        self.w0 = mod.weight.detach().clone()
        self.bias0 = mod.bias.detach().clone() if mod.bias is not None else None
        self.bases = [b.to(device=mod.weight.device, dtype=torch.float32) for b in bases]
        self.factors = [
            nn.Parameter(torch.zeros((mod.out_features, int(b.shape[0])), device=mod.weight.device, dtype=torch.float32))
            for b in self.bases
        ]
        self.enabled = True
        self.active_concept_idx: int | None = None

    def delta_weight(self) -> torch.Tensor:
        if self.active_concept_idx is not None:
            return self.factors[self.active_concept_idx] @ self.bases[self.active_concept_idx]
        total = self.factors[0] @ self.bases[0]
        for p, b in zip(self.factors[1:], self.bases[1:]):
            total = total + (p @ b)
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return F.linear(x, self.w0, self.bias0)
        eff_w = self.w0.to(x.dtype) + self.delta_weight().to(dtype=x.dtype, device=x.device)
        bias = self.bias0.to(x.dtype) if self.bias0 is not None else None
        return F.linear(x, eff_w, bias)

    def attach(self) -> None:
        self.mod.forward = self.forward

    def restore(self) -> None:
        self.mod.forward = self.orig_forward


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Solve nullspace bases and optimize separable ``attn2.{to_k,to_v}`` increments."""
    if not spec.erase:
        raise ValueError("SepME requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    kv_targets = backbone.edit_targets("text_kv")
    if not kv_targets:
        raise RuntimeError("No attn2.{to_k,to_v} modules found on backbone for SepME.")

    orig_req = {k: p.requires_grad for k, p in backbone._all_param_map().items()}
    for p in backbone.unet.parameters():
        p.requires_grad_(False)
    for p in backbone.text_encoder.parameters():
        p.requires_grad_(False)

    retain_base: list[str] = [""]
    if isinstance(spec.anchor, str) and spec.anchor.strip():
        retain_base.append(spec.anchor.strip())
    elif isinstance(spec.anchor, list):
        retain_base.extend(x.strip() for x in spec.anchor if x.strip())
    if spec.preserve:
        retain_base.extend(spec.preserve)

    # Per-concept nullspace basis: orthogonal to retain_base + other concepts c' != c
    bases: list[torch.Tensor] = []
    for i, _concept in enumerate(spec.erase):
        others = [c for j, c in enumerate(spec.erase) if j != i]
        e_ret = _extract_unique_retain_tokens(backbone, retain_base + others)
        bases.append(hp.basis_scale * compute_nullspace_basis(e_ret, svd_tol=hp.svd_tol))

    wrappers: dict[str, _SepMEWrapper] = {}
    for name, mod in kv_targets.items():
        if isinstance(mod, nn.Linear):
            w = _SepMEWrapper(mod, bases)
            w.attach()
            wrappers[name] = w

    uncond = backbone.encode([""], grad=False)
    concept_conds = [backbone.encode([c], grad=False) for c in spec.erase]
    hw = int(getattr(backbone.unet.config, "sample_size", 64))
    n_train = int(backbone._ddpm_scheduler.config.num_train_timesteps)
    gen = torch.Generator("cpu").manual_seed(spec.seed)

    losses: list[float] = []
    try:
        for c_idx, concept in enumerate(spec.erase):
            for w in wrappers.values():
                w.enabled = False
            images, _ = _load_or_generate_latents(
                backbone,
                prompts=[concept],
                num_images=min(hp.num_images, hp.iterations),
                data_dir=hp.image_dir,
                image_size=hw * 2 ** (len(backbone.vae.config.block_out_channels) - 1),
                sampling_steps=hp.sampling_steps,
                guidance_scale=hp.guidance_scale,
                sample_batch_size=8,
                vae_scale_latents=True,
                seed=spec.seed,
            )
            cond = concept_conds[c_idx]
            opt = torch.optim.Adam([w.factors[c_idx] for w in wrappers.values()], lr=hp.lr)
            ema_dir = 0.0
            for step in range(hp.iterations):
                k = step % len(images)
                z_0 = images[k : k + 1].to(device=backbone.device, dtype=backbone.dtype)
                t = torch.randint(0, n_train, (1,), generator=gen).to(backbone.device)
                noise = torch.randn(z_0.shape, generator=gen).to(z_0)
                z_t = backbone._ddpm_scheduler.add_noise(z_0, noise, t)
                for w in wrappers.values():
                    w.enabled = False
                with torch.no_grad():
                    eps_0_c = backbone.predict(z_t, t, cond)
                    eps_0_u = backbone.predict(z_t, t, uncond)
                for w in wrappers.values():
                    w.enabled = True
                    w.active_concept_idx = c_idx
                # The authors never clear the gradients, so each step follows their running sum.
                with torch.enable_grad():
                    eps_s_c = backbone.predict(z_t, t, cond)
                    eps_s_u = backbone.predict(z_t, t, uncond)
                    delta_ws = [w.delta_weight() for w in wrappers.values()]
                    loss = compute_sepme_loss(eps_s_c, eps_s_u, eps_0_c, eps_0_u, delta_ws, reg_beta=hp.reg_beta)
                    loss.backward()
                opt.step()
                dir_val = float(((eps_s_c.float() - eps_s_u.float()) * (eps_0_c.float() - eps_0_u.float())).mean().detach())
                ema_dir = dir_val if step == 0 else 0.9 * ema_dir + 0.1 * dir_val
                losses.append(float(loss.detach()))
                if step > 10 and ema_dir < hp.stop_threshold:
                    logger.info("SepME %r: stop at step %d (ema_dir=%.6f)", concept, step, ema_dir)
                    break

        # Commit combined separable weights Delta W = sum_c P_c B_c into UNet modules
        edited_keys: list[str] = []
        max_rel_edit = 0.0
        for name, w in wrappers.items():
            w.active_concept_idx = None
            with torch.no_grad():
                dw = w.delta_weight()
                w_new = w.w0 + dw.to(device=w.w0.device, dtype=w.w0.dtype)
                rel = float(dw.float().norm().item() / max(float(w.w0.float().norm().item()), 1e-12))
                max_rel_edit = max(max_rel_edit, rel)
                w.mod.weight.data.copy_(w_new)
            edited_keys.append(f"unet.{name}.weight")
    finally:
        for w in wrappers.values():
            w.restore()
        backbone.unet.eval()
        for k, p in backbone._all_param_map().items():
            if k in orig_req:
                p.requires_grad_(orig_req[k])

    wall_s = time.perf_counter() - t0
    logger.info(
        "SepME finished | concepts=%s null_dims=%s max_rel=%.6f final_loss=%.6f",
        spec.erase,
        [int(b.shape[0]) for b in bases],
        max_rel_edit,
        losses[-1] if losses else 0.0,
    )

    return {
        "edited": edited_keys,
        "metrics": {
            "n_concepts": len(spec.erase),
            "null_ranks": [int(b.shape[0]) for b in bases],
            "n_steps": len(losses),
            "final_loss": losses[-1] if losses else 0.0,
            "max_rel_edit": round(max_rel_edit, 6),
            "wall_s": round(wall_s, 4),
        },
    }
