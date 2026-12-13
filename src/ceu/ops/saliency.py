# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room saliency-mask operators for SalUn (Fan et al., ICLR 2024, arXiv:2310.12508;
# MIT reference: OPTML-Group/Unlearn-Saliency/SD/train-scripts/generate_mask.py).
"""Gradient-based weight saliency ranking and masked-gradient application helpers."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler


def threshold_saliency_gradients(
    gradients: dict[str, torch.Tensor], threshold: float = 0.5
) -> dict[str, torch.Tensor]:
    """Compute binary top-threshold saliency masks over global |grad| magnitudes."""
    thresh = float(threshold)
    if not 0.0 <= thresh <= 1.0:
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
    if not gradients:
        raise ValueError("gradients mapping must not be empty")

    abs_grads = {k: v.detach().cpu().to(torch.float32).abs() for k, v in gradients.items()}
    all_elements = -torch.cat([t.flatten() for t in abs_grads.values()])
    total_elems = int(all_elements.numel())
    threshold_index = int(total_elems * thresh)

    # Equivalent O(N) boolean indexing matching OPTML-Group/Unlearn-Saliency double-argsort ranks.
    positions = torch.argsort(all_elements)
    del all_elements
    flat_mask = torch.zeros(total_elems, dtype=torch.bool)
    if threshold_index > 0:
        flat_mask[positions[:threshold_index]] = True
    del positions

    mask: dict[str, torch.Tensor] = {}
    start = 0
    for key, tensor in abs_grads.items():
        num_elements = tensor.numel()
        mask[key] = flat_mask[start : start + num_elements].reshape(tensor.shape).clone()
        start += num_elements
    return mask


def apply_gradient_mask(
    params_by_name: dict[str, nn.Parameter], mask: dict[str, torch.Tensor]
) -> None:
    """Multiply non-None parameter gradients in-place by their binary saliency masks."""
    for name, param in params_by_name.items():
        if param.grad is None:
            continue
        if name not in mask:
            raise KeyError(f"missing saliency mask tensor for parameter {name!r}")
        m = mask[name].to(device=param.grad.device, dtype=param.grad.dtype)
        param.grad.mul_(m)


def compute_unet_saliency_mask(
    backbone: Any,
    ddpm_scheduler: DDPMScheduler,
    *,
    forget_latents: list[torch.Tensor],
    forget_conds: list[torch.Tensor],
    uncond_tokens: torch.Tensor,
    guidance_scale: float = 7.5,
    threshold: float = 0.5,
    per_sample_timestep: bool = True,
    generator: torch.Generator | None = None,
    batch_schedule: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Accumulate CFG noise-prediction ascent gradients over forget batches and threshold top entries."""
    if len(forget_latents) != len(forget_conds):
        raise ValueError("forget_latents and forget_conds must have matching batch counts")
    if not forget_latents:
        raise ValueError("forget_latents must contain at least one batch")
    if batch_schedule is not None and len(batch_schedule) != len(forget_latents):
        raise ValueError("batch_schedule length must match forget_latents length")

    all_params: dict[str, nn.Parameter] = dict(backbone.parameters("all"))
    if not all_params:
        raise ValueError("backbone.parameters('all') returned no parameters")

    for mod in backbone.text_encoders():
        mod.eval()
        mod.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)

    unet = backbone.unet
    was_training = unet.training
    prev_req_grad = {k: p.requires_grad for k, p in all_params.items()}

    num_train_timesteps = int(getattr(ddpm_scheduler.config, "num_train_timesteps", 1000))
    acc: dict[str, torch.Tensor] = {
        k: torch.zeros_like(p.detach(), device="cpu", dtype=torch.float32)
        for k, p in all_params.items()
    }

    try:
        unet.eval()
        for param in all_params.values():
            param.requires_grad_(True)

        for idx, (z0_raw, cond_raw) in enumerate(zip(forget_latents, forget_conds)):
            z0 = z0_raw.to(device=backbone.device, dtype=torch.float32)
            cond = cond_raw.to(device=backbone.device, dtype=torch.float32)
            batch_size = int(z0.shape[0])
            uncond_b = uncond_tokens.to(device=backbone.device, dtype=torch.float32).expand(
                batch_size, -1, -1
            )

            if batch_schedule is not None:
                t_raw, noise_raw = batch_schedule[idx]
                t = t_raw.to(device=backbone.device, dtype=torch.long)
                noise = noise_raw.to(device=backbone.device, dtype=torch.float32)
            else:
                t_shape = (batch_size,) if per_sample_timestep else (1,)
                t_cpu = torch.randint(
                    0,
                    num_train_timesteps,
                    t_shape,
                    generator=generator,
                    dtype=torch.long,
                )
                noise_cpu = torch.randn(z0.shape, generator=generator, dtype=torch.float32)
                t = t_cpu.to(device=backbone.device)
                noise = noise_cpu.to(device=backbone.device)

            noisy = ddpm_scheduler.add_noise(z0, noise, t)
            forget_out = unet(noisy, t, encoder_hidden_states=cond).sample
            null_out = unet(noisy, t, encoder_hidden_states=uncond_b).sample
            preds = (1.0 + float(guidance_scale)) * forget_out - float(guidance_scale) * null_out
            loss = -F.mse_loss(noise.float(), preds.float())

            unet.zero_grad(set_to_none=True)
            loss.backward()

            with torch.no_grad():
                for key, param in all_params.items():
                    if param.grad is not None:
                        acc[key].add_(param.grad.detach().cpu().to(torch.float32))
    finally:
        unet.zero_grad(set_to_none=True)
        for key, param in all_params.items():
            param.requires_grad_(prev_req_grad[key])
        unet.train(was_training)

    mask = threshold_saliency_gradients(acc, threshold=threshold)
    del acc

    total_elements = sum(int(m.numel()) for m in mask.values())
    active_elements = sum(int((m != 0).sum().item()) for m in mask.values())
    stats = {
        "threshold": float(threshold),
        "n_batches": len(forget_latents),
        "total_elements": total_elements,
        "active_elements": active_elements,
        "active_fraction": round(active_elements / max(total_elements, 1), 6),
    }
    return mask, stats
