# MIT License — Copyright (c) 2026 CEUniverse authors
"""ConceptPrune (Skilled Neuron Pruning via Wanda Activation Contrast).

Clean-room reimplementation of ConceptPrune (Chavhan et al., 2024, ``arXiv:2405.19237``,
``github.com/roychavhan/ConceptPrune``) identifying concept-skilled neurons in UNet
feed-forward blocks (``ff.net.2`` post-``GEGLU`` activations) via Wanda magnitude-times-
activation contrast ``S_target - S_base`` across denoising timesteps and zeroing
weights consistently active across >= ``select_steps`` steps.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching ConceptPrune (``arXiv:2405.19237``)."""

    model_config = ConfigDict(extra="forbid")

    num_timesteps: int = Field(default=10, ge=1)
    skill_ratio: float = Field(default=0.01, gt=0.0, le=1.0)
    select_steps: int = Field(default=5, ge=1)
    seed_samples: int = Field(default=2, ge=1)
    guidance_scale: float = Field(default=7.5, ge=0.0)


def compute_wanda_prune_mask(
    weight: torch.Tensor,
    target_act_norms: list[torch.Tensor],
    base_act_norms: list[torch.Tensor],
    *,
    skill_ratio: float = 0.01,
    select_steps: int = 5,
) -> torch.Tensor:
    """Compute binary boolean pruning mask ``[D_out, D_ff]`` over timesteps.

    For each timestep ``t``, computes ``S_t = |W| * A_t`` for target and base
    activation norms, selects the top ``skill_ratio`` positive entries of
    ``S_target - S_base``, and retains entries active in ``>= min(select_steps, T)`` steps.
    """
    n_steps = len(target_act_norms)
    if n_steps == 0 or len(base_act_norms) != n_steps:
        raise ValueError("target_act_norms and base_act_norms must have equal non-zero length")

    w_abs = weight.detach().abs().to(torch.float32)
    counts = torch.zeros_like(w_abs, dtype=torch.int32)
    n_elems = w_abs.numel()
    k = max(1, min(n_elems, int(round(float(skill_ratio) * n_elems))))

    for a_t, a_b in zip(target_act_norms, base_act_norms):
        s_t = w_abs * a_t.to(device=w_abs.device, dtype=torch.float32).unsqueeze(0)
        s_b = w_abs * a_b.to(device=w_abs.device, dtype=torch.float32).unsqueeze(0)
        diff = torch.where(s_t > s_b, s_t - s_b, torch.zeros_like(s_t))
        if not (diff > 0).any():
            continue
        vals, idx = torch.topk(diff.reshape(-1), k=k, largest=True, sorted=False)
        pos_idx = idx[vals > 0]
        if pos_idx.numel() > 0:
            step_mask = torch.zeros(n_elems, dtype=torch.int32, device=w_abs.device)
            step_mask[pos_idx] = 1
            counts += step_mask.view_as(w_abs)

    thresh = min(int(select_steps), n_steps)
    return counts >= thresh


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
    timesteps: torch.Tensor,
    latents_pool: list[torch.Tensor],
) -> dict[str, list[torch.Tensor]]:
    """Forward UNet over ``timesteps x latents_pool x prompts`` collecting normalized activation norms."""
    # acc[name][t_idx] holds sum of row-normalized squared activations [d_ff]
    acc: dict[str, list[torch.Tensor]] = {
        name: [torch.zeros(mod.in_features, dtype=torch.float32) for _ in range(len(timesteps))]
        for name, mod in ffn_layers
    }
    state = {"t_idx": 0}
    handles: list[Any] = []

    for name, mod in ffn_layers:
        def _make_hook(layer_name: str):
            def _hook(_m: nn.Module, inputs: tuple[Any, ...], _out: Any) -> None:
                inp = inputs[0].detach()
                flat = inp.reshape(-1, inp.shape[-1]).float()
                normed = F.normalize(flat, p=2, dim=1)
                col_sq = (normed ** 2).sum(dim=0).cpu()
                acc[layer_name][state["t_idx"]] += col_sq
            return _hook

        handles.append(mod.register_forward_hook(_make_hook(name)))

    try:
        cond = backbone.encode(prompts, grad=False).tokens
        # Tile latents over prompts batch cleanly (per prompt per sample keeps VRAM low)
        for t_idx, ts in enumerate(timesteps):
            state["t_idx"] = int(t_idx)
            for z in latents_pool:
                z_rep = z.expand(cond.shape[0], -1, -1, -1)
                _ = backbone.unet(z_rep, ts, encoder_hidden_states=cond).sample
    finally:
        for h in handles:
            h.remove()

    return {
        name: [torch.sqrt(sq + 1e-12) for sq in sq_list]
        for name, sq_list in acc.items()
    }


def _resolve_base_prompts(spec: RunSpec) -> list[str]:
    prompts: list[str] = []
    if isinstance(spec.anchor, str) and spec.anchor.strip():
        prompts.append(spec.anchor.strip())
    elif isinstance(spec.anchor, list):
        prompts.extend(x.strip() for x in spec.anchor if x.strip())
    if spec.preserve:
        prompts.extend(spec.preserve)
    if not prompts:
        prompts = ["", "a scenic landscape"]
    return prompts


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Identify skilled FFN neurons by Wanda contrast and zero their weights."""
    if not spec.erase:
        raise ValueError("ConceptPrune requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device="cpu").manual_seed(spec.seed)

    backbone.unet.eval()
    backbone.text_encoder.eval()
    ffn_layers = _find_ffn_out_layers(backbone.unet)

    sched = DDIMScheduler.from_config(backbone.scheduler.config)
    sched.set_timesteps(int(hp.num_timesteps), device=backbone.device)
    timesteps = sched.timesteps[: int(hp.num_timesteps)]

    in_ch = int(getattr(backbone.unet.config, "in_channels", 4))
    hw = int(getattr(backbone.unet.config, "sample_size", 64))
    latents_pool = [
        torch.randn((1, in_ch, hw, hw), generator=gen, dtype=backbone.dtype).to(backbone.device)
        for _ in range(int(hp.seed_samples))
    ]

    target_norms = _collect_timestep_norms(backbone, ffn_layers, list(spec.erase), timesteps, latents_pool)
    base_norms = _collect_timestep_norms(
        backbone,
        ffn_layers,
        _resolve_base_prompts(spec),
        timesteps,
        latents_pool,
    )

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
