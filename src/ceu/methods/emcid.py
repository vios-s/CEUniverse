# MIT License — Copyright (c) 2026 CEUniverse authors
"""EMCID (Editing Massive Concepts in Text-to-Image Diffusion Models).

Follows ``github.com/SilentView/EMCID`` (Xiong et al., 2024, ``arXiv:2403.13807``, MIT,
commit ``10a392a``; ``emcid/compute_z.py``, ``emcid/emcid_main.py``, ``emcid/layer_stats.py``):
  1) For each concept, optimise ``z*`` = last-subject-token state at the last edited layer so that
     the U-Net predicts the same noise as for the destination concept, plus a small MSE between the
     pooled text embeddings.
  2) Spread ``z* - fc2 output`` over the edited ``mlp.fc2`` layers in closed form, regularised by the
     second moment of the ``fc2`` inputs over a caption set (``spec.preserve``).
Difference from the authors' code: the generated training latents are used directly, without the VAE
decode, random flip and encode round trip.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Authors' object-editing settings; artist styles use layers 7-10 and 100 steps."""

    model_config = ConfigDict(extra="forbid")

    edit_layers: list[int] = Field(default_factory=lambda: list(range(11)), min_length=1)
    v_num_grad_steps: int = Field(default=200, ge=1)
    v_lr: float = Field(default=0.2, gt=0.0)
    v_weight_decay: float = Field(default=5e-4, ge=0.0)
    clamp_norm_factor: float = Field(default=1.5, gt=0.0)
    text_loss_weight: float = Field(default=0.01, ge=0.0)
    use_noise_loss: bool = True
    sample_steps: int = Field(default=50, ge=1)
    mom2_weight: float = Field(default=4000.0, ge=0.0)
    edit_weight: float = Field(default=0.5, gt=0.0, lt=1.0)
    templates: list[str] = Field(default_factory=lambda: ["An image of {}", "A photo of {}", "{}"], min_length=1)


def solve_emcid_normal_equations(
    cov: torch.Tensor,
    keys: torch.Tensor,
    residual: torch.Tensor,
    *,
    mom2_weight: float = 100.0,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Solve ``Delta W = R @ solve(mom2_weight * cov + K K^T + ridge * I, K)^T`` in float64.

    Args:
        cov: Second-moment covariance matrix ``[D_ff, D_ff]``.
        keys: Input key matrix ``K`` of shape ``[D_ff, M]``.
        residual: Distributed target residual ``R`` of shape ``[D_hidden, M]``.
    Returns:
        ``upd_matrix`` of shape ``[D_hidden, D_ff]`` in float64.
    """
    c64 = cov.detach().to(torch.float64)
    k64 = keys.detach().to(device=c64.device, dtype=torch.float64)
    r64 = residual.detach().to(device=c64.device, dtype=torch.float64)
    d_ff = int(c64.shape[0])
    eye = torch.eye(d_ff, dtype=torch.float64, device=c64.device)
    lhs = float(mom2_weight) * c64 + (k64 @ k64.T) + float(ridge) * eye
    adj_k = torch.linalg.solve(lhs, k64)  # [D_ff, M]
    return r64 @ adj_k.T  # [D_hidden, D_ff]


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor.strip()
        return [a] * len(spec.erase)
    if len(spec.anchor) == 0:
        return [""] * len(spec.erase)
    if len(spec.anchor) == 1:
        return [str(spec.anchor[0]).strip()] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return [str(x).strip() for x in spec.anchor]
    raise ValueError(f"anchor count ({len(spec.anchor)}) must match erase count ({len(spec.erase)})")


def _subject_token_positions(attn_mask: torch.Tensor) -> torch.Tensor:
    # Last token before EOT: prompts end with the subject (checked in run). An empty prompt falls back to EOT.
    return (attn_mask.sum(dim=1) - 2).clamp(min=1)


def _tokenize(backbone: Backbone, prompts: list[str]) -> dict[str, torch.Tensor]:
    """Pad to the longest prompt only, as the authors do."""
    tok = backbone.tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=backbone.tokenizer.model_max_length,
        return_tensors="pt",
    )
    return {k: tok[k].to(backbone.device) for k in ("input_ids", "attention_mask")}


def _first(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def _compute_target_z(
    backbone: Backbone, layer: nn.Module, concept: str, dest: str, hp: HParams, seed: int
) -> torch.Tensor:
    """Optimise the state of the last subject token at the output of ``layer`` toward ``dest``."""
    te, unet, sched = backbone.text_encoder, backbone.unet, backbone._ddpm_scheduler
    src_prompts = [t.format(concept) for t in hp.templates]
    bsz = len(src_prompts)
    src = _tokenize(backbone, src_prompts)
    dst = _tokenize(backbone, [t.format(dest) for t in hp.templates])
    pos = _subject_token_positions(src["attention_mask"])
    rows = torch.arange(bsz, device=pos.device)
    gen = torch.Generator("cpu").manual_seed(seed)

    latents = None
    with torch.no_grad():
        dest_tokens, dest_pooled = te(**dst)[0:2]
        if hp.use_noise_loss:
            # The authors' "ablate-dest" objective also trains on images of the source concept.
            latents = backbone.denoise_to(
                hp.sample_steps, backbone.encode(src_prompts), seed, n_steps=hp.sample_steps, guidance_scale=7.5
            )

    init: list[torch.Tensor] = []
    delta = torch.zeros(dest_tokens.shape[-1], device=backbone.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=hp.v_lr)

    def _inject(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        hs = _first(out)
        if not init:
            init.append(hs[0, pos[0]].detach().float().clone())
        hs = hs.clone()
        hs[rows, pos] = hs[rows, pos] + delta.to(hs.dtype)
        return (hs, *out[1:]) if isinstance(out, tuple) else hs

    hook = layer.register_forward_hook(_inject)
    try:
        for _ in range(hp.v_num_grad_steps):
            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                tokens, pooled = te(**src)[0:2]
                init_norm = init[0].norm()
                loss = hp.v_weight_decay * delta.norm() / init_norm**2
                loss = loss + hp.text_loss_weight * F.mse_loss(pooled.float(), dest_pooled.float())
                if latents is not None:
                    noise = torch.randn(latents.shape, generator=gen, dtype=latents.dtype).to(latents.device)
                    t = torch.randint(0, sched.config.num_train_timesteps, (bsz,), generator=gen).to(latents.device)
                    noisy = sched.add_noise(latents, noise, t)
                    with torch.no_grad():
                        target = unet(noisy, t, encoder_hidden_states=dest_tokens).sample
                    pred = unet(noisy, t, encoder_hidden_states=tokens).sample
                    loss = loss + F.mse_loss(pred.float(), target.float())
                loss.backward()
            opt.step()
            with torch.no_grad():
                max_norm = hp.clamp_norm_factor * init_norm
                if delta.norm() > max_norm:
                    delta.mul_(max_norm / delta.norm())
    finally:
        hook.remove()
    return (init[0] + delta.detach()).to(torch.float64)


@torch.no_grad()
def _fc2_in_out(backbone: Backbone, fc2: nn.Module, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cap: list[torch.Tensor] = []
    hook = fc2.register_forward_hook(lambda _m, inp, out: cap.extend((inp[0].detach(), out.detach())))
    try:
        tok = _tokenize(backbone, prompts)
        backbone.text_encoder(**tok)
    finally:
        hook.remove()
    return cap[0], cap[1], tok["attention_mask"]


def _second_moment(
    backbone: Backbone, fc2: nn.Module, captions: list[str], batch_size: int = 256
) -> torch.Tensor:
    """``E[k k^T]`` over the non-padding tokens of ``captions`` at the input of ``fc2``."""
    total: torch.Tensor | None = None
    count = 0
    for i in range(0, len(captions), batch_size):
        k, _, mask = _fc2_in_out(backbone, fc2, captions[i : i + batch_size])
        k = k[mask.bool()].double()
        total = k.T @ k if total is None else total + k.T @ k
        count += k.shape[0]
    assert total is not None
    return total / count


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run two-stage EMCID closed-form editing on CLIP ``text_encoder`` ``mlp.fc2``."""
    t0 = time.perf_counter()
    if any(not t.endswith("{}") for t in hp.templates):
        raise ValueError("EMCID templates must end with '{}': the edit is applied to the last subject token.")
    tm = getattr(backbone.text_encoder, "text_model", backbone.text_encoder)
    layers = tm.encoder.layers
    active_layers = sorted(set(hp.edit_layers))
    if active_layers[0] < 0 or active_layers[-1] >= len(layers):
        raise ValueError(f"edit_layers must lie in [0, {len(layers) - 1}], got {hp.edit_layers}")
    te_prefix = "text_encoder.text_model" if hasattr(backbone.text_encoder, "text_model") else "text_encoder"
    backbone.text_encoder.eval()
    backbone.unet.eval()
    backbone.text_encoder.requires_grad_(False)
    backbone.unet.requires_grad_(False)

    captions = list(spec.preserve)
    if not captions:
        captions = ["", "a scenic landscape", "an ordinary object"]
        logger.warning("EMCID: spec.preserve is empty; the paper uses 100k captions. Unrelated prompts may change.")

    z_stars: list[torch.Tensor] = []
    for i, (concept, dest) in enumerate(zip(spec.erase, _resolve_anchors(spec))):
        z_stars.append(_compute_target_z(backbone, layers[active_layers[-1]], concept, dest, hp, spec.seed + i))
        logger.info("EMCID stage 1: %d/%d %r -> %r", i + 1, len(spec.erase), concept, dest)
    z_star = torch.stack(z_stars, dim=1)  # [D_hidden, C]

    # Statistics come from the unedited encoder, so collect them before the first update.
    covs = {i: _second_moment(backbone, layers[i].mlp.fc2, captions) for i in active_layers}
    scale = (hp.edit_weight / 0.5) ** 0.5
    edited_keys: list[str] = []
    max_rel_edit = 0.0
    for idx, layer_idx in enumerate(active_layers):
        fc2: nn.Linear = layers[layer_idx].mlp.fc2
        cov = covs[layer_idx] * (1.0 - hp.edit_weight) / 0.5
        ks, outs = [], []
        for concept in spec.erase:
            k, out, mask = _fc2_in_out(backbone, fc2, [t.format(concept) for t in hp.templates])
            rows, pos = torch.arange(k.shape[0], device=k.device), _subject_token_positions(mask)
            ks.append(k[rows, pos].double().mean(dim=0))
            outs.append(out[rows, pos].double().mean(dim=0))
        residual = (z_star - torch.stack(outs, dim=1)) / (len(active_layers) - idx)
        # Layer 0 inputs have a direction with almost no variance; a ridge of 1e-6 blows the
        # update up there, and 1e-2 already changes layer 2. 1e-4 matches the authors' updates.
        upd = solve_emcid_normal_equations(
            cov, scale * torch.stack(ks, dim=1), scale * residual, mom2_weight=hp.mom2_weight, ridge=1e-4
        )
        max_rel_edit = max(max_rel_edit, float(upd.norm() / fc2.weight.double().norm()))
        with torch.no_grad():
            fc2.weight.add_(upd.to(fc2.weight.dtype))
        edited_keys.append(f"{te_prefix}.encoder.layers.{layer_idx}.mlp.fc2.weight")

    logger.info("EMCID edited layers %s max_rel=%.6f", active_layers, max_rel_edit)
    return {
        "edited": edited_keys,
        "metrics": {
            "active_layers": active_layers,
            "n_concepts": len(spec.erase),
            "n_captions": len(captions),
            "max_rel_edit": round(max_rel_edit, 6),
            "wall_s": round(time.perf_counter() - t0, 4),
        },
    }
