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
On SDXL both text encoders are edited, as in the authors' ``execute_emcid_sd_xl_text_encoders``.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone, TextCond, unet_inputs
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
    # SDXL only: layers of the second text encoder and their regularisation.
    edit_layers_2: list[int] = Field(default_factory=lambda: list(range(26, 31)), min_length=1)
    mom2_weight_2: float = Field(default=10000.0, ge=0.0)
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


def _tokenize(tokenizer: Any, prompts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    """Pad to the longest prompt only, as the authors do."""
    tok = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    )
    return {k: tok[k].to(device) for k in ("input_ids", "attention_mask")}


def _first(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


@dataclass
class _Encoder:
    """One text encoder and the layers to edit. SDXL has two, which are optimised together and edited separately."""

    name: str
    module: nn.Module
    tokenizer: Any
    edit_layers: list[int]
    mom2_weight: float

    def __post_init__(self) -> None:
        self.edit_layers = sorted(set(self.edit_layers))
        if self.edit_layers[0] < 0 or self.edit_layers[-1] >= len(self.layers):
            raise ValueError(f"edit_layers of {self.name} must lie in [0, {len(self.layers) - 1}], got {self.edit_layers}")

    @property
    def layers(self) -> nn.ModuleList:
        return getattr(self.module, "text_model", self.module).encoder.layers

    def weight_key(self, layer: int) -> str:
        prefix = f"{self.name}.text_model" if hasattr(self.module, "text_model") else self.name
        return f"{prefix}.encoder.layers.{layer}.mlp.fc2.weight"


def _encode(backbone: Backbone, encoders: list[_Encoder], inputs: list[dict[str, torch.Tensor]]) -> tuple[Any, list[torch.Tensor]]:
    """Return the U-Net condition and each encoder's pooled embedding, padded to the longest prompt only."""
    if len(encoders) == 1:
        tokens, pooled = encoders[0].module(**inputs[0])[0:2]
        return tokens, [pooled]
    outs = [e.module(**x, output_hidden_states=True) for e, x in zip(encoders, inputs)]
    mask = inputs[1]["attention_mask"]
    cond = TextCond(
        tokens=torch.cat([o.hidden_states[-2] for o in outs], dim=-1),
        pooled=outs[1].text_embeds,
        mask=mask,
        eot_index=mask.sum(dim=1) - 1,
        extras={"time_ids": backbone.time_ids(len(mask))},
    )
    return cond, [outs[0].pooler_output, outs[1].text_embeds]


class _Delta:
    """The learned shift of the last subject token at the output of an encoder's last edited layer."""

    def __init__(self, encoder: _Encoder, inputs: dict[str, torch.Tensor]) -> None:
        self.pos = _subject_token_positions(inputs["attention_mask"])
        self.rows = torch.arange(len(self.pos), device=self.pos.device)
        self.init: torch.Tensor | None = None
        self.value = torch.zeros(encoder.module.config.hidden_size, device=self.pos.device, requires_grad=True)
        # First, because transformers records hidden_states, which SDXL uses, with hooks of its own.
        self.hook = encoder.layers[encoder.edit_layers[-1]].register_forward_hook(self._inject, prepend=True)

    def _inject(self, _mod: nn.Module, _inp: Any, out: Any) -> Any:
        hs = _first(out)
        if self.init is None:
            self.init = hs[0, self.pos[0]].detach().float().clone()
        hs = hs.clone()
        hs[self.rows, self.pos] = hs[self.rows, self.pos] + self.value.to(hs.dtype)
        return (hs, *out[1:]) if isinstance(out, tuple) else hs


def _compute_target_z(
    backbone: Backbone, encoders: list[_Encoder], concept: str, dest: str, hp: HParams, seed: int
) -> list[torch.Tensor]:
    """For each encoder, optimise the state of the last subject token at its last edited layer toward ``dest``."""
    unet, sched = backbone.unet, backbone._ddpm_scheduler
    src_prompts = [t.format(concept) for t in hp.templates]
    bsz = len(src_prompts)
    src = [_tokenize(e.tokenizer, src_prompts, backbone.device) for e in encoders]
    dst = [_tokenize(e.tokenizer, [t.format(dest) for t in hp.templates], backbone.device) for e in encoders]
    gen = torch.Generator("cpu").manual_seed(seed)

    latents = None
    with torch.no_grad():
        dest_cond, dest_pooled = _encode(backbone, encoders, dst)
        if hp.use_noise_loss:
            # The authors' "ablate-dest" objective also trains on images of the source concept.
            latents = backbone.denoise_to(
                hp.sample_steps, backbone.encode(src_prompts), seed, n_steps=hp.sample_steps, guidance_scale=7.5
            )

    deltas = [_Delta(e, x) for e, x in zip(encoders, src)]
    opt = torch.optim.Adam([d.value for d in deltas], lr=hp.v_lr)
    try:
        for _ in range(hp.v_num_grad_steps):
            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                cond, pooled = _encode(backbone, encoders, src)
                loss = sum(hp.v_weight_decay * d.value.norm() / d.init.norm() ** 2 for d in deltas)
                for got, want in zip(pooled, dest_pooled):
                    loss = loss + hp.text_loss_weight * F.mse_loss(got.float(), want.float())
                if latents is not None:
                    noise = torch.randn(latents.shape, generator=gen, dtype=latents.dtype).to(latents.device)
                    t = torch.randint(0, sched.config.num_train_timesteps, (bsz,), generator=gen).to(latents.device)
                    noisy = sched.add_noise(latents, noise, t)
                    with torch.no_grad():
                        target = unet(noisy, t, **unet_inputs(dest_cond)).sample
                    pred = unet(noisy, t, **unet_inputs(cond)).sample
                    loss = loss + F.mse_loss(pred.float(), target.float())
                loss.backward()
            opt.step()
            with torch.no_grad():
                for d in deltas:
                    max_norm = hp.clamp_norm_factor * d.init.norm()
                    if d.value.norm() > max_norm:
                        d.value.mul_(max_norm / d.value.norm())
    finally:
        for d in deltas:
            d.hook.remove()
    return [(d.init + d.value.detach()).to(torch.float64) for d in deltas]


@torch.no_grad()
def _fc2_in_out(encoder: _Encoder, layer: int, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cap: list[torch.Tensor] = []
    fc2 = encoder.layers[layer].mlp.fc2
    hook = fc2.register_forward_hook(lambda _m, inp, out: cap.extend((inp[0].detach(), out.detach())))
    try:
        tok = _tokenize(encoder.tokenizer, prompts, fc2.weight.device)
        encoder.module(**tok)
    finally:
        hook.remove()
    return cap[0], cap[1], tok["attention_mask"]


def _second_moment(encoder: _Encoder, layer: int, captions: list[str], batch_size: int = 256) -> torch.Tensor:
    """``E[k k^T]`` over the non-padding tokens of ``captions`` at the input of ``fc2``."""
    total: torch.Tensor | None = None
    count = 0
    for i in range(0, len(captions), batch_size):
        k, _, mask = _fc2_in_out(encoder, layer, captions[i : i + batch_size])
        k = k[mask.bool()].double()
        total = k.T @ k if total is None else total + k.T @ k
        count += k.shape[0]
    assert total is not None
    return total / count


def _edit_encoder(
    encoder: _Encoder, z_star: torch.Tensor, concepts: list[str], captions: list[str], hp: HParams
) -> tuple[list[str], float]:
    """Spread ``z_star`` ``[D_hidden, C]`` over the edited ``fc2`` layers; return their keys and the largest relative edit."""
    # Statistics come from the unedited encoder, so collect them before the first update.
    covs = {i: _second_moment(encoder, i, captions) for i in encoder.edit_layers}
    scale = (hp.edit_weight / 0.5) ** 0.5
    max_rel_edit = 0.0
    for idx, layer_idx in enumerate(encoder.edit_layers):
        fc2: nn.Linear = encoder.layers[layer_idx].mlp.fc2
        cov = covs[layer_idx] * (1.0 - hp.edit_weight) / 0.5
        ks, outs = [], []
        for concept in concepts:
            k, out, mask = _fc2_in_out(encoder, layer_idx, [t.format(concept) for t in hp.templates])
            rows, pos = torch.arange(k.shape[0], device=k.device), _subject_token_positions(mask)
            ks.append(k[rows, pos].double().mean(dim=0))
            outs.append(out[rows, pos].double().mean(dim=0))
        residual = (z_star - torch.stack(outs, dim=1)) / (len(encoder.edit_layers) - idx)
        # Layer 0 inputs have a direction with almost no variance; a ridge of 1e-6 blows the
        # update up there, and 1e-2 already changes layer 2. 1e-4 matches the authors' updates.
        upd = solve_emcid_normal_equations(
            cov, scale * torch.stack(ks, dim=1), scale * residual, mom2_weight=encoder.mom2_weight, ridge=1e-4
        )
        max_rel_edit = max(max_rel_edit, float(upd.norm() / fc2.weight.double().norm()))
        with torch.no_grad():
            fc2.weight.add_(upd.to(fc2.weight.dtype))
    return [encoder.weight_key(i) for i in encoder.edit_layers], max_rel_edit


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run two-stage EMCID closed-form editing on the ``mlp.fc2`` layers of the text encoder, or of both on SDXL."""
    t0 = time.perf_counter()
    if any(not t.endswith("{}") for t in hp.templates):
        raise ValueError("EMCID templates must end with '{}': the edit is applied to the last subject token.")
    encoders = [_Encoder("text_encoder", backbone.text_encoder, backbone.tokenizer, hp.edit_layers, hp.mom2_weight)]
    if backbone.family == "sdxl_unet":
        encoders.append(
            _Encoder("text_encoder_2", backbone.text_encoder_2, backbone.tokenizer_2, hp.edit_layers_2, hp.mom2_weight_2)
        )
    for mod in (*backbone.text_encoders(), backbone.unet):
        mod.eval()
        mod.requires_grad_(False)

    if backbone.family == "sdxl_unet":  # 1024-pixel training would not fit on one GPU otherwise
        backbone.unet.enable_gradient_checkpointing()

    captions = list(spec.preserve)
    if not captions:
        captions = ["", "a scenic landscape", "an ordinary object"]
        logger.warning("EMCID: spec.preserve is empty; the paper uses 100k captions. Unrelated prompts may change.")

    z_stars: list[list[torch.Tensor]] = []
    for i, (concept, dest) in enumerate(zip(spec.erase, _resolve_anchors(spec))):
        z_stars.append(_compute_target_z(backbone, encoders, concept, dest, hp, spec.seed + i))
        logger.info("EMCID stage 1: %d/%d %r -> %r", i + 1, len(spec.erase), concept, dest)

    backbone.unet.disable_gradient_checkpointing()

    edited_keys: list[str] = []
    max_rel_edit = 0.0
    for encoder, zs in zip(encoders, zip(*z_stars)):
        keys, rel = _edit_encoder(encoder, torch.stack(zs, dim=1), list(spec.erase), captions, hp)
        edited_keys += keys
        max_rel_edit = max(max_rel_edit, rel)

    logger.info("EMCID edited %d layers max_rel=%.6f", len(edited_keys), max_rel_edit)
    return {
        "edited": edited_keys,
        "metrics": {
            "active_layers": encoders[0].edit_layers,
            **({"active_layers_2": encoders[1].edit_layers} if len(encoders) > 1 else {}),
            "n_concepts": len(spec.erase),
            "n_captions": len(captions),
            "max_rel_edit": round(max_rel_edit, 6),
            "wall_s": round(time.perf_counter() - t0, 4),
        },
    }
