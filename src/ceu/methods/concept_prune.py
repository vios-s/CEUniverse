# MIT License — Copyright (c) 2026 CEUniverse authors
"""ConceptPrune (Chavhan et al., ``arXiv:2405.19237``, ``github.com/ruchikachavhan/concept-prune``).

Runs paired prompts with and without the concept through the first denoising steps, scores every weight of the UNet
``ff.net.2`` layers as ``|W| * activation norm``, and zeroes weights that are in the top share of their row for the
concept and score higher with the concept than without it.
"""
from __future__ import annotations

import logging
import random
import time
import warnings
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching ConceptPrune (``arXiv:2405.19237``)."""

    model_config = ConfigDict(extra="forbid")

    num_timesteps: int = Field(default=10, ge=1)  # the first denoising steps, where the concept is decided
    sampling_steps: int = Field(default=50, ge=1)
    skill_ratio: float = Field(default=0.02, gt=0.0, le=1.0)  # 0.01 for nudity
    select_steps: int = Field(default=1, ge=1)  # prune weights selected in at least this many steps
    guidance_scale: float = Field(default=7.5, ge=0.0)
    # Builds the prompt pairs. "pairs": erase and anchor are already two equally long lists of full prompts.
    concept_type: Literal["object", "style", "pairs"] = "object"

    @model_validator(mode="after")
    def _check_steps(self) -> HParams:
        if self.num_timesteps > self.sampling_steps or self.select_steps > self.num_timesteps:
            raise ValueError("Need select_steps <= num_timesteps <= sampling_steps.")
        return self


_SCENES = (
    "on a beach", "on a wooden table", "in a garden", "in a forest", "by a river", "in a kitchen",
    "on a street", "in the snow", "in a field", "near a lake", "in a room", "in front of a house",
)  # fmt: skip
_THINGS = (
    "boat", "bridge", "house", "tree", "horse", "chair", "lamp", "river", "mountain", "street",
    "cat", "flower", "clock", "garden", "table", "door", "field", "bird", "window", "harbour",
)  # fmt: skip


def build_prompt_pairs(spec: RunSpec, concept_type: str) -> tuple[list[str], list[str]]:
    """Return equally long lists of prompts with and without the concept."""
    if concept_type == "pairs":
        anchors = list(spec.anchor) if isinstance(spec.anchor, list) else [spec.anchor]
        if len(anchors) != len(spec.erase):
            raise ValueError(f"concept_type 'pairs' needs one anchor prompt per erase prompt, got {len(anchors)} and {len(spec.erase)}.")
        return list(spec.erase), anchors
    other = spec.single_anchor().strip()
    if concept_type == "style":
        if other:
            warnings.warn("ConceptPrune ignores 'anchor' with concept_type 'style'", stacklevel=2)
        return [f"a {x} in the style of {c}" for c in spec.erase for x in _THINGS], [f"a photo of a {x}" for _ in spec.erase for x in _THINGS]
    other = other or "an empty place"
    return [f"a {c} {x}" for c in spec.erase for x in _SCENES], [f"{other} {x}" for _ in spec.erase for x in _SCENES]


def compute_wanda_prune_mask(
    weight: torch.Tensor,
    target_act_norms: list[torch.Tensor],
    base_act_norms: list[torch.Tensor],
    *,
    skill_ratio: float = 0.02,
    select_steps: int = 1,
) -> torch.Tensor:
    """Boolean mask ``[D_out, D_ff]``: top ``skill_ratio`` of each row for the concept, and above the base score."""
    if not target_act_norms or len(base_act_norms) != len(target_act_norms):
        raise ValueError("target_act_norms and base_act_norms must have equal non-zero length")
    w_abs = weight.detach().abs().to(torch.float32)
    counts = torch.zeros_like(w_abs, dtype=torch.int32)
    k = max(1, int(skill_ratio * w_abs.shape[1]))
    for a_t, a_b in zip(target_act_norms, base_act_norms, strict=True):
        s_t = w_abs * a_t.to(w_abs)
        s_b = w_abs * a_b.to(w_abs)
        top = torch.zeros_like(w_abs, dtype=torch.bool).scatter_(1, s_t.topk(k, dim=1).indices, True)
        counts += (top & (s_t > s_b)).int()
    return counts >= select_steps


def _find_ffn_out_layers(unet: nn.Module) -> list[tuple[str, nn.Linear]]:
    layers = [
        (name, mod)
        for name, mod in unet.named_modules()
        if isinstance(mod, nn.Linear) and name.endswith(".ff.net.2")
    ]
    if not layers:
        raise RuntimeError("No '*.ff.net.2' FFN output layers found on UNet.")
    return layers


@torch.no_grad()
def _collect_timestep_norms(
    backbone: Backbone,
    ffn_layers: list[tuple[str, nn.Linear]],
    prompts: list[str],
    hp: HParams,
    seed: int,
) -> dict[str, list[torch.Tensor]]:
    """Denoise each prompt with guidance and return the activation norm per layer, step and channel."""
    sq = {name: torch.zeros(hp.num_timesteps, mod.in_features, device=backbone.device) for name, mod in ffn_layers}
    step = 0

    def make_hook(name: str) -> Any:
        def hook(_m: nn.Module, inputs: tuple[Any, ...], _out: Any) -> None:
            x = inputs[0].detach().flatten(0, -2).float()
            sq[name][step] += F.normalize(x, dim=1).square().sum(dim=0)

        return hook

    handles = [mod.register_forward_hook(make_hook(name)) for name, mod in ffn_layers]
    sched = DDIMScheduler.from_config(backbone.scheduler.config)
    sched.set_timesteps(hp.sampling_steps, device=backbone.device)
    cfg = backbone.unet.config
    shape = (1, cfg.in_channels, cfg.sample_size, cfg.sample_size)
    uncond = backbone.encode([""], grad=False).tokens
    try:
        for prompt in prompts:
            cond = torch.cat([uncond, backbone.encode([prompt], grad=False).tokens])
            gen = torch.Generator("cpu").manual_seed(seed)  # the same noise with and without the concept
            z = torch.randn(shape, generator=gen).to(device=backbone.device, dtype=backbone.dtype) * sched.init_noise_sigma
            for step, t in enumerate(sched.timesteps[: hp.num_timesteps]):
                eu, ec = backbone.unet(torch.cat([z, z]), t, encoder_hidden_states=cond).sample.chunk(2)
                z = sched.step(eu + hp.guidance_scale * (ec - eu), t, z, eta=0.0).prev_sample
    finally:
        for h in handles:
            h.remove()
    return {name: list(v.sqrt().cpu()) for name, v in sq.items()}


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Identify skilled FFN neurons by Wanda contrast and zero their weights."""
    if not spec.erase:
        raise ValueError("ConceptPrune requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    backbone.unet.eval()
    backbone.text_encoder.eval()
    ffn_layers = _find_ffn_out_layers(backbone.unet)

    target_prompts, base_prompts = build_prompt_pairs(spec, hp.concept_type)
    target_norms = _collect_timestep_norms(backbone, ffn_layers, target_prompts, hp, spec.seed)
    base_norms = _collect_timestep_norms(backbone, ffn_layers, base_prompts, hp, spec.seed)

    edited_keys: list[str] = []
    total_params = 0
    total_pruned = 0
    for name, mod in ffn_layers:
        mask = compute_wanda_prune_mask(
            mod.weight,
            target_norms[name],
            base_norms[name],
            skill_ratio=hp.skill_ratio,
            select_steps=hp.select_steps,
        )
        n_pruned = int(mask.sum().item())
        total_params += int(mod.weight.numel())
        if n_pruned > 0:
            with torch.no_grad():
                mod.weight.data[mask.to(device=mod.weight.device)] = 0.0
            total_pruned += n_pruned
            edited_keys.append(f"unet.{name}.weight")

    prune_frac = float(total_pruned) / max(1, total_params)
    wall_s = time.perf_counter() - t0
    logger.info(
        "ConceptPrune pruned %d / %d FFN weights (%.4f%%) across %d layers",
        total_pruned,
        total_params,
        prune_frac * 100.0,
        len(edited_keys),
    )

    return {
        "edited": edited_keys,
        "metrics": {
            "n_ffn_layers": len(ffn_layers),
            "n_edited_layers": len(edited_keys),
            "pruned_weights": total_pruned,
            "total_ffn_weights": total_params,
            "pruned_fraction": round(prune_frac, 6),
            "wall_s": round(wall_s, 4),
        },
    }
