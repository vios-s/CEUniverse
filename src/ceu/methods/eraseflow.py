# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room implementation of EraseFlow (GFlowNet Concept Erasure, NeurIPS 2025,
# https://github.com/Abhiramkns/EraseFlow).
"""EraseFlow: GFlowNet trajectory-balance LoRA concept erasure."""
from __future__ import annotations

import logging
import math
import random
from typing import Any, Literal

import torch
import torch.nn as nn
from diffusers import DDIMScheduler, FlowMatchEulerDiscreteScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import TextCond
from ceu.backbones.flux_mmdit import set_flux_scheduler_timesteps

from ceu.ops.lora import (
    attach_peft_lora,
    extract_peft_lora_artifacts,
    merge_and_unload_peft_lora,
)
from ceu.ops.params import snapshot_parameters_cpu
from ceu.ops.targets import cfg_combine
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": False, "anchor": True}


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lora_rank: int = Field(default=4, ge=1)
    lora_alpha: int = Field(default=4, ge=1)
    init_lora_weights: Literal["gaussian", "default"] = "gaussian"
    target_modules: list[str] = Field(
        default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0"]
    )
    num_epochs: int = Field(default=20, ge=1)
    switch_epoch: int | None = Field(default=20, ge=0)
    batch_size: int = Field(default=1, ge=1)
    num_steps: int = Field(default=50, ge=2)
    early_pool: int = Field(default=40, ge=0)
    early_substeps: int = Field(default=10, ge=0)
    late_substeps: int = Field(default=10, ge=1)
    eta: float = Field(default=1.0, gt=0.0)
    guidance_scale: float = 5.0
    cfg: bool = True
    logbeta: float = 2.5
    z_init: float = -0.1953
    lr: float = Field(default=3e-4, gt=0.0)
    flow_lr: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    max_grad_norm: float = Field(default=1.0, ge=0.0)


def _left_broadcast(t: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    return t.reshape(t.shape + (1,) * (len(target_shape) - t.ndim)).broadcast_to(target_shape)


def ddim_step_with_logprob(
    scheduler: DDIMScheduler,
    model_output: torch.Tensor,
    timestep: torch.Tensor,
    sample: torch.Tensor,
    *,
    eta: float = 1.0,
    generator: torch.Generator | None = None,
    prev_sample: torch.Tensor | None = None,
    calculate_pb: bool = False,
    logp_mean: bool = True,
    prev_timestep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stochastic DDIM transition step returning forward log_pf (and optional backward log_pb)."""
    if scheduler.num_inference_steps is None:
        raise ValueError("scheduler.set_timesteps must be called before ddim_step_with_logprob")

    num_train = int(scheduler.config.num_train_timesteps)
    t_tensor = timestep if torch.is_tensor(timestep) else torch.tensor(timestep, dtype=torch.long)
    if t_tensor.ndim == 0:
        t_tensor = t_tensor.repeat(sample.shape[0])
    t_cpu = t_tensor.detach().cpu().long()

    if prev_timestep is None:
        prev_cpu = t_cpu - (num_train // int(scheduler.num_inference_steps))
    else:
        p_tensor = (
            prev_timestep
            if torch.is_tensor(prev_timestep)
            else torch.tensor(prev_timestep, dtype=torch.long)
        )
        if p_tensor.ndim == 0:
            p_tensor = p_tensor.repeat(sample.shape[0])
        prev_cpu = p_tensor.detach().cpu().long()
    prev_cpu = torch.clamp(prev_cpu, 0, num_train - 1)

    alphas = scheduler.alphas_cumprod.cpu()
    alpha_prod_t = _left_broadcast(alphas.gather(0, t_cpu), sample.shape).to(sample.device)
    alpha_prod_t_prev = _left_broadcast(alphas.gather(0, prev_cpu), sample.shape).to(sample.device)
    beta_prod_t = 1.0 - alpha_prod_t

    pred_type = scheduler.config.prediction_type
    model_out_f = model_output.float()
    sample_f = sample.float()
    if pred_type == "epsilon":
        pred_x0 = (sample_f - (beta_prod_t ** 0.5) * model_out_f) / (alpha_prod_t ** 0.5)
        pred_eps = model_out_f
    elif pred_type == "sample":
        pred_x0 = model_out_f
        pred_eps = (sample_f - (alpha_prod_t ** 0.5) * pred_x0) / (beta_prod_t ** 0.5)
    elif pred_type == "v_prediction":
        pred_x0 = (alpha_prod_t ** 0.5) * sample_f - (beta_prod_t ** 0.5) * model_out_f
        pred_eps = (alpha_prod_t ** 0.5) * model_out_f + (beta_prod_t ** 0.5) * sample_f
    else:
        raise ValueError(f"unsupported prediction_type: {pred_type!r}")

    if scheduler.config.clip_sample:
        pred_x0 = pred_x0.clamp(
            -scheduler.config.clip_sample_range, scheduler.config.clip_sample_range
        )

    beta_prod_t_prev = 1.0 - alpha_prod_t_prev
    variance = (beta_prod_t_prev / beta_prod_t.clamp_min(1e-12)) * (
        1.0 - alpha_prod_t / alpha_prod_t_prev.clamp_min(1e-12)
    )
    std_dev_t = (float(eta) * variance.clamp_min(0.0).sqrt()).clamp_min(1e-6)

    dir_coeff = (1.0 - alpha_prod_t_prev - std_dev_t ** 2).clamp_min(0.0).sqrt()
    prev_mean = (alpha_prod_t_prev ** 0.5) * pred_x0 + dir_coeff * pred_eps

    if prev_sample is None:
        noise = torch.randn(sample.shape, generator=generator, dtype=torch.float32).to(sample.device)
        prev_sample_f = prev_mean + std_dev_t * noise
    else:
        prev_sample_f = prev_sample.float()

    log_two_pi_half = 0.5 * math.log(2.0 * math.pi)
    log_pf_elem = (
        -((prev_sample_f.detach() - prev_mean) ** 2) / (2.0 * (std_dev_t ** 2))
        - torch.log(std_dev_t)
        - log_two_pi_half
    )
    reduce_dims = tuple(range(1, log_pf_elem.ndim))
    log_pf = log_pf_elem.mean(dim=reduce_dims) if logp_mean else log_pf_elem.sum(dim=reduce_dims)

    out_sample = prev_sample_f.to(dtype=sample.dtype)
    if not calculate_pb:
        return out_sample, log_pf

    alpha_ddim = (alpha_prod_t / alpha_prod_t_prev.clamp_min(1e-12)).clamp(min=1e-6, max=1.0 - 1e-6)
    pb_mean = alpha_ddim.sqrt() * prev_sample_f
    pb_std = (1.0 - alpha_ddim).sqrt()
    log_pb_elem = (
        -((sample_f.detach() - pb_mean.detach()) ** 2) / (2.0 * (pb_std ** 2))
        - torch.log(pb_std)
        - log_two_pi_half
    )
    log_pb = log_pb_elem.mean(dim=reduce_dims) if logp_mean else log_pb_elem.sum(dim=reduce_dims)
    return out_sample, log_pf, log_pb


@torch.no_grad()
def sample_ddim_trajectory(
    unet: nn.Module,
    scheduler: DDIMScheduler,
    *,
    anchor_tokens: torch.Tensor,
    uncond_tokens: torch.Tensor,
    latent_shape: tuple[int, int, int, int],
    guidance_scale: float = 5.0,
    eta: float = 1.0,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one stochastic DDIM trajectory returning (latents, next_latents, timesteps)."""
    bs = latent_shape[0]
    x = torch.randn(latent_shape, generator=generator, dtype=dtype).to(device)
    x = x * float(scheduler.init_noise_sigma)

    was_training = unet.training
    unet.eval()
    traj = [x]
    try:
        use_cfg = guidance_scale > 1.0
        cond_pair = torch.cat([uncond_tokens, anchor_tokens], dim=0) if use_cfg else anchor_tokens
        for ts in scheduler.timesteps:
            if use_cfg:
                lat_in = scheduler.scale_model_input(x.repeat(2, 1, 1, 1), ts)
                u_out, c_out = unet(lat_in, ts, encoder_hidden_states=cond_pair).sample.chunk(2)
                pred = cfg_combine(u_out, c_out, guidance_scale)
            else:
                lat_in = scheduler.scale_model_input(x, ts)
                pred = unet(lat_in, ts, encoder_hidden_states=anchor_tokens).sample
            x, _ = ddim_step_with_logprob(scheduler, pred, ts, x, eta=eta, generator=generator)
            traj.append(x)
    finally:
        unet.train(was_training)

    stacked = torch.stack(traj, dim=1)
    timesteps = scheduler.timesteps.to(device=device).unsqueeze(0).repeat(bs, 1)
    return stacked[:, :-1], stacked[:, 1:], timesteps


def _select_substep_indices(
    num_steps: int,
    early_pool: int,
    early_substeps: int,
    late_substeps: int,
    rng: random.Random,
) -> list[int]:
    if num_steps >= 50 and early_pool == 40 and early_pool + late_substeps <= num_steps:
        early = rng.sample(range(early_pool), min(early_substeps, early_pool))
        late = list(range(early_pool, early_pool + late_substeps))
        return early + late

    late_cnt = min(late_substeps, num_steps)
    pool = max(0, num_steps - late_cnt)
    early_cnt = min(early_substeps, pool)
    early = rng.sample(range(pool), early_cnt) if early_cnt > 0 else []
    late = list(range(pool, num_steps))
    return early + late


def eraseflow_trajectory_loss(
    unet: nn.Module,
    scheduler: DDIMScheduler,
    z_model: torch.Tensor,
    *,
    latents: torch.Tensor,
    next_latents: torch.Tensor,
    timesteps: torch.Tensor,
    erase_tokens: torch.Tensor,
    uncond_tokens: torch.Tensor,
    indices: list[int],
    eta: float = 1.0,
    guidance_scale: float = 5.0,
    cfg: bool = True,
    logbeta: float = 2.5,
) -> torch.Tensor:
    """Compute GFlowNet trajectory balance loss over selected DDIM substeps."""
    embeds = torch.cat([uncond_tokens, erase_tokens], dim=0) if cfg else erase_tokens
    flow_sum = torch.zeros(latents.shape[0], device=latents.device, dtype=torch.float32)

    for j in indices:
        j_lat = latents[:, j]
        next_lat = next_latents[:, j]
        t_j = timesteps[:, j]
        if cfg:
            lat_in = torch.cat([j_lat, j_lat], dim=0)
            t_in = torch.cat([t_j, t_j], dim=0)
            out_u, out_c = unet(lat_in, t_in, encoder_hidden_states=embeds).sample.chunk(2)
            noise_pred = cfg_combine(out_u, out_c, guidance_scale)
        else:
            noise_pred = unet(j_lat, t_j, encoder_hidden_states=embeds).sample

        _, log_pf, log_pb = ddim_step_with_logprob(
            scheduler,
            noise_pred,
            t_j,
            j_lat,
            eta=eta,
            prev_sample=next_lat,
            calculate_pb=True,
        )
        flow_sum = flow_sum + (log_pf - log_pb)

    total = flow_sum + (z_model.float() - float(logbeta))
    return torch.mean(total.pow(2))


def flux_sde_step_with_logprob(
    scheduler: FlowMatchEulerDiscreteScheduler,
    model_output: torch.Tensor,
    timestep: torch.Tensor | float,
    sample: torch.Tensor,
    *,
    noise_level: float = 0.7,
    prev_sample: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    calculate_pb: bool = False,
    logp_mean: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Euler-Maruyama flow-SDE step + log_pf/log_pb for 3D packed FLUX or 4D latents.

    Reimplements ``EraseFlow/flow_grpo/diffusers_patch/sd3_sde_with_logprob.py``
    without upstream's 4D-only ``view(-1, 1, 1, 1)`` shape assumption.
    """
    model_out_f = model_output.float()
    sample_f = sample.float()
    bs = sample_f.shape[0]

    t_list = (
        [timestep.item() if torch.is_tensor(timestep) else float(timestep)] * bs
        if (not torch.is_tensor(timestep) or timestep.ndim == 0)
        else [float(x.item()) for x in timestep]
    )
    step_index = [int(scheduler.index_for_timestep(t_val)) for t_val in t_list]
    max_sig_idx = len(scheduler.sigmas) - 1
    prev_step_index = [min(s + 1, max_sig_idx) for s in step_index]

    sigmas_cpu = scheduler.sigmas.cpu().float()
    sigma = _left_broadcast(sigmas_cpu[step_index], sample_f.shape).to(sample_f.device)
    sigma_prev = _left_broadcast(sigmas_cpu[prev_step_index], sample_f.shape).to(sample_f.device)
    sigma_max = float(sigmas_cpu[1].item()) if len(sigmas_cpu) > 1 else 0.999
    dt = sigma_prev - sigma  # negative along forward denoising

    denom = (1.0 - torch.where(sigma == 1.0, torch.full_like(sigma, sigma_max), sigma)).clamp_min(1e-6)
    std_dev_t = (torch.sqrt((sigma / denom).clamp_min(0.0)) * float(noise_level)).clamp_min(1e-6)

    sigma_safe = sigma.clamp_min(1e-6)
    prev_sample_mean = (
        sample_f * (1.0 + (std_dev_t**2) / (2.0 * sigma_safe) * dt)
        + model_out_f * (1.0 + (std_dev_t**2) * (1.0 - sigma) / (2.0 * sigma_safe)) * dt
    )
    step_std = (std_dev_t * torch.sqrt((-dt).clamp_min(1e-8))).clamp_min(1e-6)

    if prev_sample is None:
        noise = torch.randn(sample_f.shape, generator=generator, dtype=torch.float32).to(sample_f.device)
        prev_sample_f = prev_sample_mean + step_std * noise
    else:
        prev_sample_f = prev_sample.float()

    log_two_pi_half = 0.5 * math.log(2.0 * math.pi)
    log_pf_elem = (
        -((prev_sample_f.detach() - prev_sample_mean) ** 2) / (2.0 * (step_std**2))
        - torch.log(step_std)
        - log_two_pi_half
    )
    reduce_dims = tuple(range(1, log_pf_elem.ndim))
    log_pf = log_pf_elem.mean(dim=reduce_dims) if logp_mean else log_pf_elem.sum(dim=reduce_dims)

    out_sample = prev_sample_f.to(dtype=sample.dtype)
    if not calculate_pb:
        return out_sample, log_pf

    mu_fwd = prev_sample_f.detach() + model_out_f * dt
    log_pb_elem = (
        -((sample_f.detach() - mu_fwd) ** 2) / (2.0 * (step_std**2))
        - torch.log(step_std)
        - log_two_pi_half
    )
    log_pb = log_pb_elem.mean(dim=reduce_dims) if logp_mean else log_pb_elem.sum(dim=reduce_dims)
    return out_sample, log_pf, log_pb


def _predict_flux_tr(
    transformer: nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    cond: TextCond,
    guidance_scale: float | None,
    num_train_timesteps: int,
) -> torch.Tensor:
    bs = x_t.shape[0]
    t_vec = t if torch.is_tensor(t) else torch.tensor(t, device=x_t.device, dtype=x_t.dtype)
    t_norm = t_vec.to(device=x_t.device, dtype=x_t.dtype).reshape(-1).expand(bs) / float(num_train_timesteps)
    use_guid = bool(getattr(getattr(transformer, "config", None), "guidance_embeds", False))
    guid_arg = (
        torch.full((bs,), float(guidance_scale if guidance_scale is not None else 3.5), device=x_t.device, dtype=x_t.dtype)
        if use_guid
        else None
    )
    return transformer(
        hidden_states=x_t,
        timestep=t_norm,
        guidance=guid_arg,
        pooled_projections=cond.pooled,
        encoder_hidden_states=cond.tokens,
        txt_ids=cond.extras["txt_ids"],
        img_ids=cond.extras["img_ids"],
        return_dict=False,
    )[0]


def _run_eraseflow_flux(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run EraseFlow GFlowNet LoRA training on FLUX MMDiT."""
    for mod in backbone.text_encoders():
        mod.eval()
        mod.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)

    before_cpu = snapshot_parameters_cpu(backbone)
    flux_targets = (
        ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "to_q", "to_k", "to_v", "to_out.0"]
        if hp.target_modules == ["to_q", "to_k", "to_v", "to_out.0"]
        else list(hp.target_modules)
    )
    init_arg: bool | str = "gaussian" if hp.init_lora_weights == "gaussian" else True
    peft_tr = attach_peft_lora(
        backbone.transformer,
        target_modules=flux_targets,
        rank=hp.lora_rank,
        lora_alpha=hp.lora_alpha,
        init_lora_weights=init_arg,
    )
    if backbone.device.type != "cpu" and hasattr(peft_tr, "enable_gradient_checkpointing"):
        peft_tr.enable_gradient_checkpointing()
    backbone.transformer = peft_tr
    lora_params = [p for p in peft_tr.parameters() if p.requires_grad]
    if not lora_params:
        raise RuntimeError(f"EraseFlow FLUX LoRA matched 0 parameters for target_modules={flux_targets}")

    z_model = nn.Parameter(torch.tensor(hp.z_init, device=backbone.device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": hp.lr, "weight_decay": hp.weight_decay},
            {"params": [z_model], "lr": hp.flow_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    shape, img_ids = backbone.default_packed_latent_shape(hp.batch_size)
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(backbone.scheduler.config)
    set_flux_scheduler_timesteps(scheduler, hp.num_steps, backbone.device, image_seq_len=shape[1])
    num_train_t = int(getattr(scheduler.config, "num_train_timesteps", 1000))

    anchor_str = (
        spec.anchor.strip()
        if isinstance(spec.anchor, str)
        else (spec.anchor[0].strip() if spec.anchor else "")
    )
    if not anchor_str:
        anchor_str = "a person"

    def _batch_cond(prompt_text: str) -> TextCond:
        c = backbone.encode([prompt_text] * hp.batch_size, grad=False)
        return TextCond(
            tokens=c.tokens.detach(),
            pooled=c.pooled.detach() if c.pooled is not None else None,
            mask=c.mask.detach(),
            eot_index=c.eot_index.detach(),
            extras={
                "txt_ids": c.extras["txt_ids"].detach(),
                "img_ids": img_ids.detach(),
            },
        )

    anchor_cond = _batch_cond(anchor_str)
    erase_conds = [_batch_cond(c) for c in spec.erase]
    offloaded_mods: list[nn.Module] = []
    if backbone.device.type != "cpu":
        for mod in (*backbone.text_encoders(), getattr(backbone, "vae", None)):
            if mod is not None:
                mod.to("cpu")
                offloaded_mods.append(mod)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)
    cached_traj: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    losses: list[float] = []

    try:
        for epoch in range(hp.num_epochs):
            if hp.switch_epoch is None or epoch <= hp.switch_epoch or cached_traj is None:
                with torch.no_grad():
                    x = torch.randn(shape, generator=gen, dtype=backbone.dtype).to(backbone.device)
                    peft_tr.eval()
                    traj = [x]
                    for ts in scheduler.timesteps:
                        v_pred = _predict_flux_tr(
                            peft_tr, x, ts, anchor_cond, hp.guidance_scale, num_train_t
                        )
                        x, _ = flux_sde_step_with_logprob(
                            scheduler, v_pred, ts, x, noise_level=0.7, generator=gen
                        )
                        traj.append(x)
                    stacked = torch.stack(traj, dim=1)
                    ts_mat = scheduler.timesteps.to(device=backbone.device).unsqueeze(0).repeat(hp.batch_size, 1)
                    cached_traj = (stacked[:, :-1], stacked[:, 1:], ts_mat)

            latents, next_latents, timesteps = cached_traj
            peft_tr.train()
            for c_idx, erase_cond in enumerate(erase_conds):
                indices = _select_substep_indices(
                    hp.num_steps, hp.early_pool, hp.early_substeps, hp.late_substeps, rng
                )
                flow_sum = torch.zeros(latents.shape[0], device=latents.device, dtype=torch.float32)
                for j in indices:
                    j_lat = latents[:, j]
                    next_lat = next_latents[:, j]
                    t_j = timesteps[:, j]
                    v_pred = _predict_flux_tr(
                        peft_tr, j_lat, t_j, erase_cond, hp.guidance_scale, num_train_t
                    )
                    _, log_pf = flux_sde_step_with_logprob(
                        scheduler,
                        v_pred,
                        t_j,
                        j_lat,
                        noise_level=0.7,
                        prev_sample=next_lat,
                    )
                    flow_sum = flow_sum + log_pf  # the FLUX objective has no backward term (paper App. E)
                loss = torch.mean((flow_sum + (z_model.float() - float(hp.logbeta))).pow(2))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if hp.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, hp.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_([z_model], hp.max_grad_norm)
                optimizer.step()
                losses.append(float(loss.detach().item()))
    finally:
        for mod in offloaded_mods:
            mod.to(backbone.device)

    lora_sd, lora_cfg = extract_peft_lora_artifacts(peft_tr)
    merged_tr, edited_keys = merge_and_unload_peft_lora(
        peft_tr, before_cpu, prefix="transformer."
    )
    backbone.transformer = merged_tr
    backbone.transformer.eval()
    logger.info("EraseFlow (flux_mmdit) finished: loss=%.6f edited=%d", losses[-1], len(edited_keys))

    return {
        "edited": edited_keys,
        "lora_state_dict": lora_sd,
        "lora_config": lora_cfg,
        "metrics": {
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "loss_mean": sum(losses) / len(losses),
            "z_model_final": float(z_model.detach().item()),
            "n_lora_tensors": len(lora_sd),
            "n_merged_edited_keys": len(edited_keys),
        },
    }


def run(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run EraseFlow GFlowNet LoRA training and emit both PEFT adapter and merged denoiser delta."""
    if getattr(backbone, "family", "sd_unet") == "flux_mmdit":
        return _run_eraseflow_flux(backbone, spec, hp, logger)
    for mod in backbone.text_encoders():
        mod.eval()
        mod.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)

    base_snapshot_cpu = {
        k: p.detach().cpu().clone() for k, p in backbone.unet.named_parameters()
    }
    init_arg: bool | str = "gaussian" if hp.init_lora_weights == "gaussian" else True
    peft_unet = attach_peft_lora(
        backbone.unet,
        target_modules=hp.target_modules,
        rank=hp.lora_rank,
        lora_alpha=hp.lora_alpha,
        init_lora_weights=init_arg,
    )
    if backbone.device.type != "cpu" and hasattr(peft_unet, "enable_gradient_checkpointing"):
        peft_unet.enable_gradient_checkpointing()  # the loss keeps the graph of 20 UNet passes
    backbone.unet = peft_unet

    lora_params = [p for p in peft_unet.parameters() if p.requires_grad]
    if not lora_params:
        raise RuntimeError(f"EraseFlow LoRA matched 0 parameters for target_modules={hp.target_modules}")

    z_model = nn.Parameter(
        torch.tensor(hp.z_init, device=backbone.device, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": hp.lr, "weight_decay": hp.weight_decay},
            {"params": [z_model], "lr": hp.flow_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    scheduler.set_timesteps(hp.num_steps, device=backbone.device)

    anchor_str = (
        spec.anchor.strip()
        if isinstance(spec.anchor, str)
        else (spec.anchor[0].strip() if spec.anchor else "")
    )
    if not anchor_str:
        anchor_str = "a person"

    uncond_tokens = backbone.encode([""] * hp.batch_size, grad=False).tokens.detach()
    anchor_tokens = backbone.encode([anchor_str] * hp.batch_size, grad=False).tokens.detach()
    erase_tokens_list = [
        backbone.encode([concept] * hp.batch_size, grad=False).tokens.detach()
        for concept in spec.erase
    ]

    in_c = int(peft_unet.config.in_channels)
    sp = int(peft_unet.config.sample_size)
    latent_shape = (hp.batch_size, in_c, sp, sp)

    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)
    cached_traj: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    losses: list[float] = []

    for epoch in range(hp.num_epochs):
        if hp.switch_epoch is None or epoch <= hp.switch_epoch or cached_traj is None:
            cached_traj = sample_ddim_trajectory(
                peft_unet,
                scheduler,
                anchor_tokens=anchor_tokens,
                uncond_tokens=uncond_tokens,
                latent_shape=latent_shape,
                guidance_scale=hp.guidance_scale,
                eta=hp.eta,
                generator=gen,
                device=backbone.device,
                dtype=backbone.dtype,
            )

        latents, next_latents, timesteps = cached_traj
        peft_unet.train()
        for c_idx, erase_tok in enumerate(erase_tokens_list):
            indices = _select_substep_indices(
                hp.num_steps, hp.early_pool, hp.early_substeps, hp.late_substeps, rng
            )
            loss = eraseflow_trajectory_loss(
                peft_unet,
                scheduler,
                z_model,
                latents=latents,
                next_latents=next_latents,
                timesteps=timesteps,
                erase_tokens=erase_tok,
                uncond_tokens=uncond_tokens,
                indices=indices,
                eta=hp.eta,
                guidance_scale=hp.guidance_scale,
                cfg=hp.cfg,
                logbeta=hp.logbeta,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, hp.max_grad_norm)
                torch.nn.utils.clip_grad_norm_([z_model], hp.max_grad_norm)
            optimizer.step()

            loss_f = float(loss.detach().item())
            losses.append(loss_f)
            if (
                epoch == 0
                or (epoch + 1) % max(1, hp.num_epochs // 8) == 0
                or epoch + 1 == hp.num_epochs
            ):
                logger.info(
                    "epoch=%d/%d concept=%d loss=%.6f z_model=%.4f",
                    epoch + 1,
                    hp.num_epochs,
                    c_idx,
                    loss_f,
                    float(z_model.detach().item()),
                )

    lora_sd, lora_cfg = extract_peft_lora_artifacts(peft_unet)
    merged_unet, edited_keys = merge_and_unload_peft_lora(peft_unet, base_snapshot_cpu)
    backbone.unet = merged_unet
    backbone.unet.eval()

    return {
        "edited": edited_keys,
        "lora_state_dict": lora_sd,
        "lora_config": lora_cfg,
        "metrics": {
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "loss_mean": sum(losses) / len(losses),
            "z_model_final": float(z_model.detach().item()),
            "n_lora_tensors": len(lora_sd),
            "n_merged_edited_keys": len(edited_keys),
        },
    }
