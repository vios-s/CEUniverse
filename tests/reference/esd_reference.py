# MIT License — Copyright (c) 2026 CEUniverse authors
# Transcribed strictly as a CPU test oracle from reference/scripts/esd_train.py (author: Yuyang, MIT)
# and rohitgandikota/erasing@a2189e9 (MIT). Never imported by runtime code.
"""Literal reference oracle for ESD-x and ESD-u training steps."""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler


def ref_is_trainable(name: str, variant: str = "esd-u") -> bool:
    """Exact transcription of reference/scripts/esd_train.py::is_trainable."""
    if variant == "esd-x":
        return "attn2" in name
    if variant != "esd-u":
        raise ValueError(f"Unsupported variant: {variant}")
    return "attn2" not in name and not name.startswith(
        ("time_embedding.", "conv_norm_out.", "conv_out.")
    )


@torch.no_grad()
def ref_partial_ddim(
    student: Any,
    scheduler: DDIMScheduler,
    latents: torch.Tensor,
    embeddings: torch.Tensor,
    stop: int,
    guidance: float,
) -> torch.Tensor:
    """Exact transcription of reference/scripts/esd_train.py::partial_ddim."""
    for timestep in scheduler.timesteps[:stop]:
        inputs = scheduler.scale_model_input(latents.repeat(2, 1, 1, 1), timestep)
        unconditional, conditional = student(
            inputs, timestep, encoder_hidden_states=embeddings
        ).sample.chunk(2)
        noise = unconditional + guidance * (conditional - unconditional)
        latents = scheduler.step(noise, timestep, latents, eta=0.0).prev_sample
    return latents


def ref_esd_step_loss_and_grads(
    unet_base: torch.nn.Module,
    scheduler_config: Any,
    *,
    uncond_emb: torch.Tensor,
    erase_emb: torch.Tensor,
    anchor_emb: torch.Tensor,
    z_T_raw: torch.Tensor,
    stop_index: int,
    variant: str = "esd-x",
    sampling_steps: int = 50,
    start_guidance: float = 3.0,
    eta: float = 1.0,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Compute reference single-step ESD loss and parameter gradients."""
    student = copy.deepcopy(unet_base).float().train()
    teacher = copy.deepcopy(unet_base).float().eval().requires_grad_(False)

    names: list[str] = []
    params: list[torch.nn.Parameter] = []
    for name, p in student.named_parameters():
        flag = ref_is_trainable(name, variant)
        p.requires_grad_(flag)
        if flag:
            names.append(f"unet.{name}")
            params.append(p)

    sched = DDIMScheduler.from_config(
        scheduler_config, clip_sample=False, set_alpha_to_one=False, steps_offset=1
    )
    sched.set_timesteps(sampling_steps, device=z_T_raw.device)
    timestep = sched.timesteps[stop_index]

    ddim_embeddings = torch.cat([uncond_emb.float(), erase_emb.float()], dim=0)
    teacher_embeddings = torch.cat([anchor_emb.float(), erase_emb.float()], dim=0)

    with torch.no_grad():
        latents = z_T_raw.float() * sched.init_noise_sigma
        latents = ref_partial_ddim(student, sched, latents, ddim_embeddings, stop_index, start_guidance)
        teacher_input = sched.scale_model_input(latents.repeat(2, 1, 1, 1), timestep)
        null, conditional = teacher(
            teacher_input, timestep, encoder_hidden_states=teacher_embeddings
        ).sample.chunk(2)
        target = null - eta * (conditional - null)

    pred = student(
        sched.scale_model_input(latents, timestep),
        timestep,
        encoder_hidden_states=erase_emb.float(),
    ).sample
    loss = F.mse_loss(pred, target)
    loss.backward()
    grads = {n: p.grad.detach().cpu().clone() for n, p in zip(names, params)}
    return float(loss.detach().item()), grads


def ref_esd_train_steps(
    unet_base: torch.nn.Module,
    scheduler_config: Any,
    *,
    uncond_emb: torch.Tensor,
    erase_emb: torch.Tensor,
    anchor_emb: torch.Tensor,
    step_schedule: list[tuple[int, torch.Tensor]],
    variant: str = "esd-x",
    lr: float = 1e-5,
    sampling_steps: int = 50,
    start_guidance: float = 3.0,
    eta: float = 1.0,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Run exact multi-step reference ESD Adam optimization and return final weights."""
    student = copy.deepcopy(unet_base).float().train()
    teacher = copy.deepcopy(unet_base).float().eval().requires_grad_(False)

    params: list[torch.nn.Parameter] = []
    for name, p in student.named_parameters():
        flag = ref_is_trainable(name, variant)
        p.requires_grad_(flag)
        if flag:
            params.append(p)

    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, foreach=False)
    sched = DDIMScheduler.from_config(
        scheduler_config, clip_sample=False, set_alpha_to_one=False, steps_offset=1
    )
    ddim_embeddings = torch.cat([uncond_emb.float(), erase_emb.float()], dim=0)
    teacher_embeddings = torch.cat([anchor_emb.float(), erase_emb.float()], dim=0)

    losses: list[float] = []
    for stop_index, z_T_raw in step_schedule:
        sched.set_timesteps(sampling_steps, device=z_T_raw.device)
        timestep = sched.timesteps[stop_index]
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            latents = z_T_raw.float() * sched.init_noise_sigma
            latents = ref_partial_ddim(
                student, sched, latents, ddim_embeddings, stop_index, start_guidance
            )
            teacher_input = sched.scale_model_input(latents.repeat(2, 1, 1, 1), timestep)
            null, conditional = teacher(
                teacher_input, timestep, encoder_hidden_states=teacher_embeddings
            ).sample.chunk(2)
            target = null - eta * (conditional - null)
        pred = student(
            sched.scale_model_input(latents, timestep),
            timestep,
            encoder_hidden_states=erase_emb.float(),
        ).sample
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))

    weights = {f"unet.{k}": v.detach().cpu().clone() for k, v in student.state_dict().items()}
    return weights, losses
