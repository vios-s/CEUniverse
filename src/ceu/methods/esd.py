# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room implementation of Erased Stable Diffusion (Gandikota et al., ICCV 2023,
# arXiv:2303.07345; MIT reference: rohitgandikota/erasing).
"""ESD-x (cross-attention) and ESD-u (non-cross-attention) denoiser fine-tuning."""
from __future__ import annotations

import logging
import random
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, FlowMatchEulerDiscreteScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import TextCond, unet_inputs
from ceu.backbones.flux_mmdit import set_flux_scheduler_timesteps

from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.targets import (
    make_esd_ddim_scheduler,
    negative_guidance_target,
    partial_ddim_rollout,
    resolve_esd_timestep,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": False, "anchor": True}


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant: Literal["esd-x", "esd-u"] = "esd-x"
    iterations: int = Field(default=1000, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    negative_guidance: float = 1.0
    start_guidance: float = 3.0
    flux_guidance: float = 1.0  # FLUX only: guidance input of the training predictions
    sampling_steps: int = Field(default=50, ge=1)
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddim_exact"
    gradient_checkpointing: bool = False
    max_grad_norm: float | None = None
    foreach: bool = False


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        return [spec.anchor] * len(spec.erase)
    if len(spec.anchor) == 0:
        return [""] * len(spec.erase)
    if len(spec.anchor) == 1:
        return [spec.anchor[0]] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return list(spec.anchor)
    raise ValueError(
        f"anchor list length ({len(spec.anchor)}) must be 0, 1, or match erase length ({len(spec.erase)})"
    )


def esd_train_step(
    student: nn.Module,
    teacher: nn.Module,
    scheduler: DDIMScheduler,
    *,
    uncond_tokens: torch.Tensor | TextCond,
    erase_token: torch.Tensor | TextCond,
    anchor_token: torch.Tensor | TextCond,
    latents_z_T: torch.Tensor,
    stop_index: int,
    start_guidance: float = 3.0,
    negative_guidance: float = 1.0,
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddim_exact",
    num_train_timesteps: int = 1000,
    rng: random.Random | None = None,
    precomputed_timestep: torch.Tensor | None = None,
    rollout_unet: nn.Module | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute a single ESD MSE loss tensor from initial noise z_T and DDIM stop_index.

    ``rollout_unet`` makes the training latents (default: the student).
    """
    timestep = (
        precomputed_timestep.to(device=latents_z_T.device, dtype=torch.long)
        if precomputed_timestep is not None
        else resolve_esd_timestep(
            scheduler,
            stop_index,
            mode=timestep_mode,
            num_train_timesteps=num_train_timesteps,
            rng=rng,
            device=latents_z_T.device,
        )
    )

    with torch.no_grad():
        latents = partial_ddim_rollout(
            rollout_unet or student,
            scheduler,
            latents_z_T,
            uncond_tokens,
            erase_token,
            stop_index,
            guidance_scale=start_guidance,
        )
        teacher_in = scheduler.scale_model_input(latents.repeat(2, 1, 1, 1), timestep)
        pred_anchor, pred_erase = teacher(
            teacher_in, timestep, **unet_inputs(anchor_token, erase_token)
        ).sample.chunk(2)
        target = negative_guidance_target(pred_anchor, pred_erase, eta=negative_guidance)

    student_in = scheduler.scale_model_input(latents, timestep)
    pred_student = student(student_in, timestep, **unet_inputs(erase_token)).sample
    loss = F.mse_loss(pred_student.float(), target.float())
    return loss, int(timestep.item())


def _run_esd_flux(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    step_schedule: list[tuple[int, torch.Tensor, int]] | None = None,
) -> dict[str, Any]:
    """Fine-tune FLUX transformer parameters with rectified-flow ESD negative guidance."""
    erase_prompts = list(spec.erase)
    anchor_prompts = _resolve_anchors(spec)
    selector: TrainParamSelector = "flux_attn" if hparams.variant == "esd-x" else "noxattn"

    orig_dtype = backbone.transformer.dtype
    work_dtype = orig_dtype
    if backbone.device.type == "cpu" and orig_dtype != torch.float32:
        backbone.transformer.to(dtype=torch.float32)
        work_dtype = torch.float32

    teacher = clone_frozen_unet(backbone)
    selected_keys, params = configure_trainable_params(backbone, selector)
    before_cpu = snapshot_parameters_cpu(backbone)
    student = backbone.transformer
    use_gc = hparams.gradient_checkpointing or (
        backbone.device.type != "cpu" and sum(p.numel() for p in student.parameters()) > 100_000_000
    )
    if use_gc and hasattr(student, "enable_gradient_checkpointing"):
        student.enable_gradient_checkpointing()

    unique_prompts = list(dict.fromkeys([""] + erase_prompts + anchor_prompts))
    cond_all = backbone.encode(unique_prompts, grad=False)
    cond_map: dict[str, TextCond] = {}
    txt_ids = cond_all.extras.get("txt_ids")
    shape, img_ids = backbone.default_packed_latent_shape(1)
    for idx, txt in enumerate(unique_prompts):
        cond_map[txt] = TextCond(
            tokens=cond_all.tokens[idx : idx + 1].detach().to(device=backbone.device, dtype=work_dtype),
            pooled=(
                cond_all.pooled[idx : idx + 1].detach().to(device=backbone.device, dtype=work_dtype)
                if cond_all.pooled is not None
                else None
            ),
            mask=cond_all.mask[idx : idx + 1].detach(),
            eot_index=cond_all.eot_index[idx : idx + 1].detach(),
            extras={
                "txt_ids": txt_ids.to(device=backbone.device, dtype=work_dtype) if txt_ids is not None else None,
                "img_ids": img_ids.to(device=backbone.device, dtype=work_dtype),
            },
        )
    uncond_cond = cond_map[""]

    offloaded_mods: list[nn.Module] = []
    if backbone.device.type != "cpu":
        for mod in (*backbone.text_encoders(), getattr(backbone, "vae", None)):
            if mod is not None:
                mod.to("cpu")
                offloaded_mods.append(mod)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scheduler = FlowMatchEulerDiscreteScheduler.from_config(backbone.scheduler.config)
    set_flux_scheduler_timesteps(scheduler, hparams.sampling_steps, backbone.device, image_seq_len=shape[1])
    num_train = float(getattr(scheduler.config, "num_train_timesteps", 1000))
    use_guid = bool(getattr(student.config, "guidance_embeds", False))

    def _predict_tr(model: nn.Module, x_in: torch.Tensor, t_val: torch.Tensor, c: TextCond, g_scale: float | None) -> torch.Tensor:
        t_norm = t_val.to(device=x_in.device, dtype=work_dtype).reshape(-1).expand(x_in.shape[0]) / num_train
        g_arg = (
            torch.full((x_in.shape[0],), float(g_scale if g_scale is not None else 3.5), device=x_in.device, dtype=work_dtype)
            if use_guid
            else None
        )
        return model(
            hidden_states=x_in,
            timestep=t_norm,
            guidance=g_arg,
            pooled_projections=c.pooled,
            encoder_hidden_states=c.tokens,
            txt_ids=c.extras["txt_ids"],
            img_ids=c.extras["img_ids"],
            return_dict=False,
        )[0]

    optimizer = torch.optim.Adam(
        params, lr=hparams.lr, betas=(0.9, 0.999), eps=1e-8, foreach=hparams.foreach
    )
    rng = random.Random(spec.seed)
    lat_gen = torch.Generator("cpu").manual_seed(spec.seed)
    losses: list[float] = []
    grad_norms: list[float] = []
    n_steps = len(step_schedule) if step_schedule is not None else int(hparams.iterations)

    try:
        for step_idx in range(n_steps):
            set_flux_scheduler_timesteps(scheduler, hparams.sampling_steps, backbone.device, image_seq_len=shape[1])
            if step_schedule is not None:
                stop_idx, z_T_raw, c_idx = step_schedule[step_idx]
                z_T = z_T_raw.to(device=backbone.device, dtype=work_dtype)
            else:
                c_idx = 0 if len(erase_prompts) == 1 else rng.randrange(len(erase_prompts))
                stop_idx = rng.randrange(len(scheduler.timesteps))
                z_T = torch.randn(shape, generator=lat_gen, dtype=work_dtype).to(backbone.device)

            erase_c = cond_map[erase_prompts[c_idx]]
            anchor_c = cond_map[anchor_prompts[c_idx]]
            timestep = scheduler.timesteps[stop_idx].to(device=backbone.device, dtype=work_dtype)

            with torch.no_grad():
                latents = z_T
                for i in range(stop_idx):
                    ts = scheduler.timesteps[i]
                    if use_guid:
                        v_p = _predict_tr(teacher, latents, ts, erase_c, hparams.start_guidance)
                    else:
                        vu = _predict_tr(teacher, latents, ts, uncond_cond, None)
                        vc = _predict_tr(teacher, latents, ts, erase_c, None)
                        v_p = vu + float(hparams.start_guidance) * (vc - vu)
                    sig_cur = scheduler.sigmas[i].to(device=latents.device, dtype=torch.float32)
                    sig_next = scheduler.sigmas[i + 1].to(device=latents.device, dtype=torch.float32)
                    latents = (latents.float() + (sig_next - sig_cur) * v_p.float()).to(dtype=work_dtype)

                v_anchor = _predict_tr(teacher, latents, timestep, anchor_c, hparams.flux_guidance)
                v_erase = _predict_tr(teacher, latents, timestep, erase_c, hparams.flux_guidance)
                target = negative_guidance_target(v_anchor, v_erase, eta=hparams.negative_guidance)

            optimizer.zero_grad(set_to_none=True)
            v_student = _predict_tr(student, latents, timestep, erase_c, hparams.flux_guidance)
            loss = F.mse_loss(v_student.float(), target.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite ESD FLUX loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            clip_max = float(hparams.max_grad_norm) if hparams.max_grad_norm is not None else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(params, clip_max, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach().item()))
            grad_norms.append(float(grad_norm.item()))
    finally:
        if use_gc and hasattr(student, "disable_gradient_checkpointing"):
            student.disable_gradient_checkpointing()
        student.eval()
        student.requires_grad_(False)
        del teacher
        for mod in offloaded_mods:
            mod.to(backbone.device)

    edit_summary = summarize_parameter_edits(before_cpu, backbone, selected_keys)
    if student.dtype != orig_dtype:
        student.to(dtype=orig_dtype)

    return {
        "edited": selected_keys,
        "metrics": {
            "variant": hparams.variant,
            "selector": selector,
            "n_steps": n_steps,
            "n_trainable_params": sum(p.numel() for p in params),
            "loss_first": round(losses[0], 8) if losses else 0.0,
            "loss_last": round(losses[-1], 8) if losses else 0.0,
            "loss_mean": round(sum(losses) / len(losses), 8) if losses else 0.0,
            "grad_norm_last": round(grad_norms[-1], 6) if grad_norms else 0.0,
            **edit_summary,
        },
    }


def run(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    step_schedule: list[tuple[int, torch.Tensor, int]] | None = None,
) -> dict[str, Any]:
    """Fine-tune UNet or FLUX MMDiT parameters with ESD-x or ESD-u objective."""
    if getattr(backbone, "family", "sd_unet") == "flux_mmdit":
        return _run_esd_flux(backbone, spec, hparams, log, step_schedule=step_schedule)
    erase_prompts = list(spec.erase)
    anchor_prompts = _resolve_anchors(spec)
    selector: TrainParamSelector = "xattn" if hparams.variant == "esd-x" else "noxattn"

    orig_unet_dtype = backbone.unet.dtype
    if orig_unet_dtype != torch.float32:
        backbone.unet.to(dtype=torch.float32)

    teacher = clone_frozen_unet(backbone)
    selected_keys, params = configure_trainable_params(backbone, selector)
    before_cpu = snapshot_parameters_cpu(backbone)
    student = backbone.unet
    if hparams.gradient_checkpointing:
        student.enable_gradient_checkpointing()

    # Encode all unique conditioning prompts once while text_encoder stays frozen.
    unique_prompts = list(dict.fromkeys([""] + erase_prompts + anchor_prompts))
    cond_all = backbone.encode(unique_prompts, grad=False)
    is_sdxl = backbone.family == "sdxl_unet"
    tok_map: dict[str, torch.Tensor | TextCond] = {}
    for i, txt in enumerate(unique_prompts):
        row = cond_all.map(lambda x: x[i : i + 1].detach().float())
        tok_map[txt] = row if is_sdxl else row.tokens
    uncond_tok = tok_map[""]

    scheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config,
        sampling_steps=hparams.sampling_steps,
        device=backbone.device,
    )
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
    if str(getattr(scheduler.config, "prediction_type", "epsilon")) != "epsilon":
        raise ValueError(f"ESD currently expects epsilon prediction_type, got {scheduler.config.prediction_type}")

    optimizer = torch.optim.Adam(
        params, lr=hparams.lr, betas=(0.9, 0.999), eps=1e-8, foreach=hparams.foreach
    )

    rng = random.Random(spec.seed)
    lat_gen = torch.Generator("cpu").manual_seed(spec.seed)
    in_ch = int(student.config.in_channels)
    hw = int(student.config.sample_size)

    losses: list[float] = []
    grad_norms: list[float] = []
    n_steps = len(step_schedule) if step_schedule is not None else int(hparams.iterations)

    try:
        for step_idx in range(n_steps):
            scheduler.set_timesteps(hparams.sampling_steps, device=backbone.device)
            if step_schedule is not None:
                stop_idx, z_T_raw, c_idx = step_schedule[step_idx]
                z_T = z_T_raw.to(device=backbone.device, dtype=torch.float32) * scheduler.init_noise_sigma
            else:
                c_idx = 0 if len(erase_prompts) == 1 else rng.randrange(len(erase_prompts))
                stop_idx = rng.randrange(len(scheduler.timesteps))
                z_T = (
                    torch.randn((1, in_ch, hw, hw), generator=lat_gen, dtype=torch.float32)
                    .to(backbone.device)
                    * scheduler.init_noise_sigma
                )

            optimizer.zero_grad(set_to_none=True)
            loss, t_val = esd_train_step(
                student,
                teacher,
                scheduler,
                uncond_tokens=uncond_tok,
                erase_token=tok_map[erase_prompts[c_idx]],
                anchor_token=tok_map[anchor_prompts[c_idx]],
                latents_z_T=z_T,
                stop_index=stop_idx,
                start_guidance=hparams.start_guidance,
                negative_guidance=hparams.negative_guidance,
                timestep_mode=hparams.timestep_mode,
                num_train_timesteps=num_train_t,
                rng=rng,
                # The authors' SDXL trainer samples the training latents with the original weights.
                rollout_unet=teacher if is_sdxl else None,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite ESD training loss at step {step_idx + 1}: {loss.item()}")

            loss.backward()
            clip_max = float(hparams.max_grad_norm) if hparams.max_grad_norm is not None else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(params, clip_max, error_if_nonfinite=True)
            gnorm_val = float(grad_norm.item())
            if gnorm_val == 0.0 and erase_prompts[c_idx] != anchor_prompts[c_idx]:
                raise RuntimeError(f"zero gradient norm encountered at step {step_idx + 1}")
            optimizer.step()

            loss_val = float(loss.detach().item())
            losses.append(loss_val)
            grad_norms.append(gnorm_val)
            if step_idx == 0 or (step_idx + 1) % 100 == 0 or step_idx + 1 == n_steps:
                log.info(
                    "ESD (%s) step %d/%d t=%d loss=%.6f grad_norm=%.4f",
                    hparams.variant,
                    step_idx + 1,
                    n_steps,
                    t_val,
                    loss_val,
                    gnorm_val,
                )
    finally:
        if hparams.gradient_checkpointing:
            student.disable_gradient_checkpointing()
        student.eval()
        student.requires_grad_(False)
        del teacher

    edit_summary = summarize_parameter_edits(before_cpu, backbone, selected_keys)
    if orig_unet_dtype != torch.float32:
        student.to(dtype=orig_unet_dtype)

    n_params_trainable = sum(p.numel() for p in params)
    return {
        "edited": selected_keys,
        "metrics": {
            "variant": hparams.variant,
            "selector": selector,
            "n_steps": n_steps,
            "n_trainable_params": n_params_trainable,
            "loss_first": round(losses[0], 8) if losses else 0.0,
            "loss_last": round(losses[-1], 8) if losses else 0.0,
            "loss_mean": round(sum(losses) / len(losses), 8) if losses else 0.0,
            "grad_norm_last": round(grad_norms[-1], 6) if grad_norms else 0.0,
            **edit_summary,
        },
    }
