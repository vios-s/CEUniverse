# MIT License — Copyright (c) 2026 CEUniverse authors
"""TraSCE (Trajectory Steering for Concept Erasure).

Clean-room reimplementation of TraSCE (arXiv:2412.07658,
``github.com/SonyResearch/TraSCE``) steering denoising trajectories away from
erased concept predictions. As in the official code, every step

* predicts ``eps_uncond + s * (eps_cond - eps_neg)``: the anchor stays the empty
  prompt, unlike standard negative prompting, which anchors at ``eps_neg``;
* moves the latent by the gradient of
  ``loss = -guidance_loss_scale * exp(-||eps_cond - eps_neg||_2 / sigma)``.

Implemented as a ``backbone.unet`` hook plus a DDIM scheduler that applies the
latent shift (a shift of ``x_t`` is not well defined for multistep samplers).
"""
from __future__ import annotations

import logging
import time
from typing import Any

import torch
import torch.nn as nn
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}


class HParams(BaseModel):
    """Hyperparameters matching TraSCE (``arXiv:2412.07658``)."""

    model_config = ConfigDict(extra="forbid")

    guidance_loss_scale: float = Field(default=1.5, ge=0.0)
    discrepancy_scale: float = Field(default=1.0, ge=0.0)
    sigma: float = Field(default=2.0, gt=0.0)
    warmup_steps: int = Field(default=0, ge=0)
    end_step: int = Field(default=1000, ge=1)
    use_negative_cfg: bool = True


def compute_trasce_discrepancy_loss(
    eps_cond: torch.Tensor,
    eps_neg: torch.Tensor,
    *,
    guidance_loss_scale: float = 20.0,
    sigma: float = 2.0,
) -> torch.Tensor:
    """Compute TraSCE exponential repulsion objective ``-s * exp(-||eps_cond - eps_neg||_2 / sigma)``."""
    bsz = int(eps_cond.shape[0])
    dist = torch.norm((eps_cond.float() - eps_neg.float()).reshape(bsz, -1), p=2, dim=-1)
    return (-float(guidance_loss_scale) * torch.exp(-dist / float(sigma))).sum()


def _compute_trasce_grad_and_neg(
    unet: nn.Module,
    latents_cond: torch.Tensor,
    timestep: Any,
    cond_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    *,
    guidance_loss_scale: float = 1.5,
    sigma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute latent gradient ``d loss / d z_t`` and negative prediction ``eps_neg``."""
    with torch.enable_grad():
        z = latents_cond.detach().clone().requires_grad_(True)
        out_cond = unet(z, timestep, encoder_hidden_states=cond_emb)
        eps_cond = out_cond[0] if isinstance(out_cond, tuple) else out_cond.sample
        out_neg = unet(z, timestep, encoder_hidden_states=neg_emb)
        eps_neg = out_neg[0] if isinstance(out_neg, tuple) else out_neg.sample
        loss = compute_trasce_discrepancy_loss(
            eps_cond,
            eps_neg,
            guidance_loss_scale=guidance_loss_scale,
            sigma=sigma,
        )
        grad = torch.autograd.grad(loss, z, retain_graph=False, create_graph=False)[0]
    return grad.detach(), eps_neg.detach()


def compute_trasce_gradient(
    unet: nn.Module,
    latents_cond: torch.Tensor,
    timestep: Any,
    cond_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    *,
    guidance_loss_scale: float = 20.0,
    sigma: float = 2.0,
) -> torch.Tensor:
    """Compute latent gradient ``d loss / d z_t`` for TraSCE steering."""
    grad, _ = _compute_trasce_grad_and_neg(
        unet,
        latents_cond,
        timestep,
        cond_emb,
        neg_emb,
        guidance_loss_scale=guidance_loss_scale,
        sigma=sigma,
    )
    return grad


def remove_trasce_hooks(backbone: Backbone) -> int:
    """Remove the TraSCE hook and restore the original scheduler."""
    attached = getattr(backbone, "_trasce_attached", None)
    if attached is None:
        return 0
    handle, scheduler = attached
    handle.remove()
    backbone.scheduler = scheduler
    backbone._trasce_attached = None
    return 1


def install_trasce_hooks(backbone: Backbone, cfg: dict[str, Any], neg_cond: torch.Tensor) -> None:
    """Attach the UNet hook and a DDIM scheduler whose ``step`` applies the latent shift."""
    remove_trasce_hooks(backbone)
    state: dict[str, Any] = {"in_hook": False, "prev_t": None, "step_idx": 0, "shift": None}
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    ddim_step = scheduler.step

    def step(model_output: torch.Tensor, timestep: Any, sample: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        shift, state["shift"] = state["shift"], None
        if shift is not None:
            sample = sample - shift.to(sample.dtype)
        return ddim_step(model_output, timestep, sample, *args, **kwargs)

    scheduler.step = step
    handle = backbone.unet.register_forward_hook(
        _make_trasce_unet_hook(
            neg_cond.to(device=backbone.device),
            state,
            **{
                k: cfg[k]
                for k in ("guidance_loss_scale", "discrepancy_scale", "sigma", "warmup_steps", "end_step", "use_negative_cfg")
            },
        ),
        with_kwargs=True,
    )
    backbone._trasce_attached = (handle, backbone.scheduler)
    backbone.scheduler = scheduler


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


def _make_trasce_unet_hook(
    neg_cond: torch.Tensor,
    state: dict[str, Any],
    *,
    guidance_loss_scale: float,
    discrepancy_scale: float,
    sigma: float,
    warmup_steps: int,
    end_step: int,
    use_negative_cfg: bool = True,
):
    def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        if state["in_hook"]:
            return output

        sample_in = args[0] if len(args) > 0 else kwargs.get("sample")
        timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
        enc_in = args[2] if len(args) > 2 else kwargs.get("encoder_hidden_states")
        if sample_in is None or timestep is None or enc_in is None or sample_in.shape[0] % 2 != 0:
            return output

        cur_t = _extract_timestep_scalar(timestep)
        if state["prev_t"] is None or cur_t > state["prev_t"]:
            state["step_idx"] = 0

        step_idx = int(state["step_idx"])
        state["step_idx"] += 1
        state["prev_t"] = cur_t

        if not (warmup_steps <= step_idx < end_step):
            return output

        out_sample = _extract_sample(output)
        noise_pred_uncond, noise_pred_text = out_sample.chunk(2, dim=0)
        latents_cond = sample_in.chunk(2, dim=0)[1]
        cond_emb = enc_in.chunk(2, dim=0)[1].detach()
        bsz = int(latents_cond.shape[0])
        neg_emb = neg_cond.to(device=latents_cond.device, dtype=latents_cond.dtype).expand(bsz, -1, -1)

        if isinstance(timestep, torch.Tensor) and timestep.ndim >= 1 and timestep.shape[0] > 1:
            t_cond = timestep.chunk(2, dim=0)[1]
        else:
            t_cond = timestep

        state["in_hook"] = True
        try:
            grad, eps_neg = _compute_trasce_grad_and_neg(
                module,
                latents_cond,
                t_cond,
                cond_emb,
                neg_emb,
                guidance_loss_scale=guidance_loss_scale,
                sigma=sigma,
            )
        finally:
            state["in_hook"] = False

        state["shift"] = float(discrepancy_scale) * grad
        if use_negative_cfg:
            # The pipeline computes u + s * (c - u); this c makes it u + s * (eps_cond - eps_neg).
            noise_pred_text = noise_pred_uncond + noise_pred_text - eps_neg.to(dtype=noise_pred_text.dtype)
        merged = torch.cat([noise_pred_uncond, noise_pred_text], dim=0)
        return _rebuild_output(output, merged)

    return _hook


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Encode negative concept prompt and install re-entrancy-guarded TraSCE hook on UNet."""
    if not spec.erase:
        raise ValueError("TraSCE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    remove_trasce_hooks(backbone)

    all_before_cpu = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}
    backbone.unet.eval()
    backbone.text_encoder.eval()

    neg_prompt = ", ".join(spec.erase)
    neg_cond = backbone.encode([neg_prompt], grad=False).tokens.detach()

    cfg = {
        "method": "trasce",
        "concepts": list(spec.erase),
        "neg_prompt": neg_prompt,
        **hp.model_dump(),
        "layers": ["unet"],
    }
    install_trasce_hooks(backbone, cfg, neg_cond)

    max_all_diff = max(
        (
            float((p.detach().cpu() - all_before_cpu[k]).abs().max().item())
            for k, p in backbone._all_param_map().items()
        ),
        default=0.0,
    )
    wall_s = time.perf_counter() - t0
    logger.info(
        "TraSCE hook installed | scale=%.2f disc=%.3f sigma=%.2f concepts=%s",
        hp.guidance_loss_scale,
        hp.discrepancy_scale,
        hp.sigma,
        spec.erase,
    )

    return {
        "edited": [],
        "hook_config": cfg,
        "hook_tensors": {
            "neg_cond": neg_cond.cpu(),
        },
        "metrics": {
            "n_hook_layers": 1,
            "guidance_loss_scale": float(hp.guidance_loss_scale),
            "discrepancy_scale": float(hp.discrepancy_scale),
            "max_frozen_abs_diff": max_all_diff,
            "wall_s": round(wall_s, 4),
        },
    }
