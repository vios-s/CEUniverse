# MIT License — Copyright (c) 2026 CEUniverse authors
"""SLD (Safe Latent Diffusion).

Clean-room reimplementation of Safe Latent Diffusion (Schramowski et al., CVPR 2023,
``arXiv:2211.05105``, ``github.com/ml-research/safe-latent-diffusion``) applying
classifier-free safety guidance with exponential-moving safety momentum as a
re-entrancy-guarded ``inference_hook`` on ``backbone.unet`` with zero permanent
model weight modifications.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}

SLD_PRESETS: dict[str, tuple[float, int, float, float, float]] = {
    "weak": (200.0, 15, 0.0, 0.0, 0.0),
    "medium": (1000.0, 10, 0.01, 0.3, 0.4),
    "strong": (2000.0, 7, 0.025, 0.5, 0.7),
    "max": (5000.0, 0, 1.0, 0.5, 0.7),
}


_SLD_FIELDS = ("sld_guidance_scale", "sld_warmup_steps", "sld_threshold", "sld_momentum_scale", "sld_mom_beta")


class HParams(BaseModel):
    """Hyperparameters matching Safe Latent Diffusion (``arXiv:2211.05105``)."""

    model_config = ConfigDict(extra="forbid")

    preset: Literal["weak", "medium", "strong", "max", "custom"] = "medium"
    sld_guidance_scale: float = Field(default=1000.0, ge=0.0)
    sld_warmup_steps: int = Field(default=10, ge=0)
    sld_threshold: float = 0.01
    sld_momentum_scale: float = Field(default=0.3, ge=0.0)
    sld_mom_beta: float = Field(default=0.4, ge=0.0, le=1.0)
    remove_existing_hooks: bool = True

    @model_validator(mode="after")
    def _check_preset(self) -> HParams:
        if self.preset != "custom":
            for name, value in zip(_SLD_FIELDS, SLD_PRESETS[self.preset]):
                if name in self.model_fields_set and getattr(self, name) != value:
                    raise ValueError(f"{name} only has an effect with preset 'custom'")
        return self

    def resolved_params(self) -> tuple[float, int, float, float, float]:
        if self.preset != "custom":
            return SLD_PRESETS[self.preset]
        return (
            float(self.sld_guidance_scale),
            int(self.sld_warmup_steps),
            float(self.sld_threshold),
            float(self.sld_momentum_scale),
            float(self.sld_mom_beta),
        )


def compute_sld_step(
    noise_pred_uncond: torch.Tensor,
    noise_pred_text: torch.Tensor,
    noise_pred_safety: torch.Tensor,
    safety_momentum: torch.Tensor | None,
    *,
    step_idx: int,
    sld_guidance_scale: float = 1000.0,
    sld_warmup_steps: int = 10,
    sld_threshold: float = 0.01,
    sld_momentum_scale: float = 0.3,
    sld_mom_beta: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute one SLD guidance step (Schramowski et al. Eq. 3-8).

    Returns ``(adjusted_noise_pred_text, next_safety_momentum, noise_guidance_safety)``
    where ``adjusted_noise_pred_text`` shifts the conditional branch so standard CFG
    ``uncond + w * (adjusted_text - uncond)`` reproduces ``uncond + w * ((text - uncond) - safety)``.
    """
    if safety_momentum is None or safety_momentum.shape != noise_pred_text.shape:
        momentum = torch.zeros_like(noise_pred_text)
    else:
        momentum = safety_momentum

    scale = torch.clamp(torch.abs(noise_pred_text - noise_pred_safety) * float(sld_guidance_scale), max=1.0)
    safety_concept_scale = torch.where(
        (noise_pred_text - noise_pred_safety) >= float(sld_threshold),
        torch.zeros_like(scale),
        scale,
    )
    noise_guidance_safety = (noise_pred_safety - noise_pred_uncond) * safety_concept_scale
    noise_guidance_safety = noise_guidance_safety + float(sld_momentum_scale) * momentum
    next_momentum = float(sld_mom_beta) * momentum + (1.0 - float(sld_mom_beta)) * noise_guidance_safety

    if int(step_idx) >= int(sld_warmup_steps):
        adjusted_text = noise_pred_text - noise_guidance_safety
    else:
        adjusted_text = noise_pred_text

    return adjusted_text, next_momentum, noise_guidance_safety


def remove_sld_hooks(backbone: Backbone) -> int:
    """Remove any SLD forward hook attached to ``backbone.unet``."""
    removed = 0
    handle = getattr(backbone, "_sld_hook_handle", None)
    if handle is not None:
        handle.remove()
        setattr(backbone, "_sld_hook_handle", None)
        removed += 1
    unet_handle = getattr(backbone.unet, "_ceu_sld_hook_handle", None)
    if unet_handle is not None and unet_handle is not handle:
        unet_handle.remove()
        setattr(backbone.unet, "_ceu_sld_hook_handle", None)
        removed += 1
    elif unet_handle is not None:
        setattr(backbone.unet, "_ceu_sld_hook_handle", None)
    return removed


def _extract_sample(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "sample"):
        return output.sample
    return output


def _rebuild_output(output: Any, sample: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (sample, *output[1:])
    if hasattr(output, "sample") and isinstance(output, dict):
        out = dict(output)
        out["sample"] = sample
        return type(output)(**out)
    if hasattr(output, "sample"):
        return type(output)(sample=sample)
    return sample


def _extract_timestep_scalar(timestep: Any) -> int:
    if isinstance(timestep, torch.Tensor):
        return int(timestep.reshape(-1)[0].item())
    return int(timestep)


def _make_sld_unet_hook(
    safety_cond: torch.Tensor,
    *,
    sld_guidance_scale: float,
    sld_warmup_steps: int,
    sld_threshold: float,
    sld_momentum_scale: float,
    sld_mom_beta: float,
):
    state: dict[str, Any] = {
        "in_hook": False,
        "prev_t": None,
        "step_idx": 0,
        "safety_momentum": None,
    }

    def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        if state["in_hook"]:
            return output
        sample_in = args[0] if len(args) > 0 else kwargs.get("sample")
        timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
        if sample_in is None or timestep is None or sample_in.shape[0] % 2 != 0:
            return output

        out_sample = _extract_sample(output)
        noise_pred_uncond, noise_pred_text = out_sample.chunk(2, dim=0)
        latents_cond = sample_in.chunk(2, dim=0)[1]
        bsz = int(latents_cond.shape[0])

        cur_t = _extract_timestep_scalar(timestep)
        if (
            state["prev_t"] is None
            or cur_t > state["prev_t"]
            or state["safety_momentum"] is None
            or state["safety_momentum"].shape != noise_pred_text.shape
        ):
            state["step_idx"] = 0
            state["safety_momentum"] = torch.zeros_like(noise_pred_text)

        safety_emb = safety_cond.to(device=latents_cond.device, dtype=latents_cond.dtype).expand(bsz, -1, -1)
        if isinstance(timestep, torch.Tensor) and timestep.ndim >= 1 and timestep.shape[0] > 1:
            t_cond = timestep.chunk(2, dim=0)[1]
        else:
            t_cond = timestep

        state["in_hook"] = True
        try:
            with torch.no_grad():
                safety_out = module(latents_cond, t_cond, encoder_hidden_states=safety_emb)
                noise_pred_safety = _extract_sample(safety_out)
        finally:
            state["in_hook"] = False

        adjusted_text, next_mom, _ = compute_sld_step(
            noise_pred_uncond,
            noise_pred_text,
            noise_pred_safety,
            state["safety_momentum"],
            step_idx=state["step_idx"],
            sld_guidance_scale=sld_guidance_scale,
            sld_warmup_steps=sld_warmup_steps,
            sld_threshold=sld_threshold,
            sld_momentum_scale=sld_momentum_scale,
            sld_mom_beta=sld_mom_beta,
        )
        state["safety_momentum"] = next_mom.detach()
        state["step_idx"] += 1
        state["prev_t"] = cur_t

        merged = torch.cat([noise_pred_uncond, adjusted_text], dim=0)
        return _rebuild_output(output, merged)

    return _hook


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Encode safety prompt and install re-entrancy-guarded SLD forward hook on ``backbone.unet``."""
    if not spec.erase:
        raise ValueError("SLD requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    if hp.remove_existing_hooks:
        remove_sld_hooks(backbone)

    all_before_cpu = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}
    backbone.unet.eval()
    backbone.text_encoder.eval()

    safety_prompt = ", ".join(spec.erase)
    safety_cond = backbone.encode([safety_prompt], grad=False).tokens.detach()

    s_scale, warmup, thresh, mom_scale, mom_beta = hp.resolved_params()
    handle = backbone.unet.register_forward_hook(
        _make_sld_unet_hook(
            safety_cond,
            sld_guidance_scale=s_scale,
            sld_warmup_steps=warmup,
            sld_threshold=thresh,
            sld_momentum_scale=mom_scale,
            sld_mom_beta=mom_beta,
        ),
        with_kwargs=True,
    )
    setattr(backbone, "_sld_hook_handle", handle)
    setattr(backbone.unet, "_ceu_sld_hook_handle", handle)

    max_all_diff = max(
        (
            float((p.detach().cpu() - all_before_cpu[k]).abs().max().item())
            for k, p in backbone._all_param_map().items()
        ),
        default=0.0,
    )
    wall_s = time.perf_counter() - t0
    logger.info(
        "SLD hook installed | preset=%s scale=%.1f warmup=%d mom=%.2f concepts=%s",
        hp.preset,
        s_scale,
        warmup,
        mom_scale,
        spec.erase,
    )

    return {
        "edited": [],
        "hook_config": {
            "method": "sld",
            "preset": hp.preset,
            "concepts": list(spec.erase),
            "safety_prompt": safety_prompt,
            "sld_guidance_scale": float(s_scale),
            "sld_warmup_steps": int(warmup),
            "sld_threshold": float(thresh),
            "sld_momentum_scale": float(mom_scale),
            "sld_mom_beta": float(mom_beta),
            "layers": ["unet"],
        },
        "hook_tensors": {
            "safety_cond": safety_cond.cpu(),
        },
        "metrics": {
            "n_hook_layers": 1,
            "sld_guidance_scale": float(s_scale),
            "sld_warmup_steps": int(warmup),
            "max_frozen_abs_diff": max_all_diff,
            "wall_s": round(wall_s, 4),
        },
    }
