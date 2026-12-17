# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room implementation of SalUn (Fan et al., ICLR 2024 Spotlight, arXiv:2310.12508;
# MIT reference: OPTML-Group/Unlearn-Saliency/SD/train-scripts/{generate_mask,random_label,nsfw_removal}.py,
# plus compatibility mode matching erase-eval/train_methods/train_salun.py).
"""Gradient-based weight-saliency denoiser fine-tuning (SalUn)."""
from __future__ import annotations

import logging
import math
import random
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

from ceu.methods.esd import esd_train_step
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.saliency import apply_gradient_mask, compute_unet_saliency_mask
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: Literal["random_label", "esd_masked"] = "random_label"
    selector: TrainParamSelector = "full"

    # Saliency mask generation
    mask_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    mask_guidance_scale: float = 7.5
    mask_batch_size: int = Field(default=8, ge=1)
    mask_per_sample_timestep: bool = True

    # Dataset / latent generation (used by masking and random_label)
    forget_data_dir: str | None = None
    remain_data_dir: str | None = None
    num_forget_images: int = Field(default=800, ge=1)
    num_remain_images: int = Field(default=800, ge=0)
    image_size: int = Field(default=512, ge=8)
    data_sampling_steps: int = Field(default=50, ge=1)
    data_guidance_scale: float = 7.5
    data_batch_size: int = Field(default=8, ge=1)
    vae_scale_latents: bool = True
    prompt_template: str = "{concept}"

    # Random-label training (SalUn Eq. 7)
    alpha: float = Field(default=0.5, ge=0.0)
    epochs: int = Field(default=5, ge=1)
    batch_size: int = Field(default=8, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    max_grad_norm: float | None = None
    foreach: bool = False
    gradient_checkpointing: bool = False

    # Masked-ESD compatibility training (erase-eval train_salun.py)
    iterations: int = Field(default=1000, ge=1)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    sampling_steps: int = Field(default=50, ge=1)
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin"


def _format_prompt(concept: str, template: str) -> str:
    txt = str(concept).strip()
    if template == "{concept}":
        return txt
    low = txt.lower()
    if low.startswith("an image of ") or low.startswith("a photo of "):
        return txt
    return template.format(concept=txt)


def _resolve_list_prompts(raw: str | list[str], template: str) -> list[str]:
    if isinstance(raw, str):
        items = [raw] if raw.strip() else [""]
    else:
        items = list(raw) if len(raw) > 0 else [""]
    return [_format_prompt(item, template) if item.strip() else "" for item in items]


def _resolve_anchors(erase_prompts: list[str], raw_anchor: str | list[str], template: str) -> list[str]:
    anchors = _resolve_list_prompts(raw_anchor, template)
    if len(anchors) == 1:
        return anchors * len(erase_prompts)
    if len(anchors) == len(erase_prompts):
        return anchors
    raise ValueError(
        f"anchor length ({len(anchors)}) must be 0, 1, or match erase length ({len(erase_prompts)})"
    )


def _image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            lambda im: im.convert("RGB"),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )


def _load_or_generate_latents(
    backbone: Any,
    *,
    prompts: list[str],
    num_images: int,
    data_dir: str | None,
    image_size: int,
    sampling_steps: int,
    guidance_scale: float,
    sample_batch_size: int,
    vae_scale_latents: bool,
    seed: int,
) -> tuple[torch.Tensor, list[str]]:
    """Return CPU float32 VAE latents [N, C, H, W] paired with per-sample text prompts."""
    vae = getattr(backbone, "vae", None)
    if vae is None:
        raise RuntimeError("SalUn requires a VAE component to prepare image latents")

    tfm = _image_transform(image_size)
    if data_dir is not None:
        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"SalUn data directory does not exist: {root}")
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(f"no images found under SalUn data directory: {root}")
        if num_images > 0:
            files = files[:num_images]
        pil_images = [Image.open(p) for p in files]
        assigned_prompts = [prompts[i % len(prompts)] for i in range(len(pil_images))]
    else:
        assigned_prompts = [prompts[i % len(prompts)] for i in range(num_images)]
        sample_seeds = [seed + i for i in range(num_images)]
        pil_images = backbone.sample(
            assigned_prompts,
            sample_seeds,
            steps=sampling_steps,
            guidance_scale=guidance_scale,
            size=image_size,
            batch_size=sample_batch_size,
        )

    vae.eval()
    vae.requires_grad_(False)
    vae_device = next(vae.parameters()).device
    vae_dtype = next(vae.parameters()).dtype
    scale = float(getattr(vae.config, "scaling_factor", 0.18215)) if vae_scale_latents else 1.0
    lat_gen = torch.Generator("cpu").manual_seed(seed)

    latent_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(pil_images), sample_batch_size):
            batch_pils = pil_images[start : start + sample_batch_size]
            pix = torch.stack([tfm(im) for im in batch_pils], dim=0).to(
                device=vae_device, dtype=vae_dtype
            )
            dist = vae.encode(pix).latent_dist
            # Keep generator on CPU for reproducible cross-device latent draws.
            mean = dist.mean.detach().cpu().to(torch.float32)
            std = dist.std.detach().cpu().to(torch.float32)
            eps = torch.randn(mean.shape, generator=lat_gen, dtype=torch.float32)
            latent_chunks.append((mean + std * eps) * scale)
    return torch.cat(latent_chunks, dim=0), assigned_prompts


def salun_random_label_step(
    unet: nn.Module,
    ddpm_scheduler: DDPMScheduler,
    *,
    forget_latents: torch.Tensor,
    pseudo_latents: torch.Tensor,
    forget_cond: torch.Tensor,
    pseudo_cond: torch.Tensor,
    t_forget: torch.Tensor,
    noise_forget: torch.Tensor,
    remain_latents: torch.Tensor,
    remain_cond: torch.Tensor,
    t_remain: torch.Tensor,
    noise_remain: torch.Tensor,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute one SalUn Random-Label + Remain DDPM MSE training step (Eq. 7)."""
    remain_noisy = ddpm_scheduler.add_noise(remain_latents, noise_remain, t_remain)
    remain_pred = unet(remain_noisy, t_remain, encoder_hidden_states=remain_cond).sample
    remain_loss = F.mse_loss(remain_pred.float(), noise_remain.float())

    forget_noisy = ddpm_scheduler.add_noise(forget_latents, noise_forget, t_forget)
    pseudo_noisy = ddpm_scheduler.add_noise(pseudo_latents, noise_forget, t_forget)
    forget_out = unet(forget_noisy, t_forget, encoder_hidden_states=forget_cond).sample
    with torch.no_grad():
        pseudo_out = unet(pseudo_noisy, t_forget, encoder_hidden_states=pseudo_cond).sample.detach()
    forget_loss = F.mse_loss(forget_out.float(), pseudo_out.float())

    total_loss = forget_loss + float(alpha) * remain_loss
    metrics = {
        "loss_total": float(total_loss.detach().item()),
        "loss_forget": float(forget_loss.detach().item()),
        "loss_remain": float(remain_loss.detach().item()),
    }
    return total_loss, metrics


def _make_latent_batches(
    latents: torch.Tensor,
    prompts: list[str],
    tok_map: dict[str, torch.Tensor],
    batch_size: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    batched_latents: list[torch.Tensor] = []
    batched_conds: list[torch.Tensor] = []
    n_items = int(latents.shape[0])
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        batched_latents.append(latents[start:end])
        cond = torch.cat([tok_map[p] for p in prompts[start:end]], dim=0)
        batched_conds.append(cond.detach().cpu().to(torch.float32))
    return batched_latents, batched_conds


def _verify_mask_invariance(
    before_cpu: dict[str, torch.Tensor],
    backbone: Any,
    selected_keys: list[str],
    mask: dict[str, torch.Tensor],
) -> dict[str, Any]:
    all_params = backbone.parameters("all")
    max_masked_out = 0.0
    n_changed_elems = 0
    selected_active = 0
    selected_total = 0

    with torch.no_grad():
        for name in selected_keys:
            cur = all_params[name].detach().cpu().to(torch.float32)
            prev = before_cpu[name].to(torch.float32)
            active = mask[name].detach().cpu().bool()
            selected_active += int(active.sum().item())
            selected_total += int(active.numel())

            diff = (cur - prev).abs()
            n_changed_elems += int((diff > 0.0).sum().item())
            if not active.all():
                masked_diff = float(diff[~active].max().item())
                if masked_diff > max_masked_out:
                    max_masked_out = masked_diff

    if max_masked_out > 0.0:
        raise RuntimeError(f"masked-out parameters changed during SalUn: max_abs={max_masked_out:.3e}")

    all_active = sum(int((m != 0).sum().item()) for m in mask.values())
    all_total = sum(int(m.numel()) for m in mask.values())
    return {
        "n_changed_elements": n_changed_elems,
        "max_masked_out_abs_diff": max_masked_out,
        "mask_active_elements_all_unet": all_active,
        "mask_active_fraction_all_unet": round(all_active / max(all_total, 1), 6),
        "mask_active_elements_selected": selected_active,
        "mask_active_fraction_selected": round(selected_active / max(selected_total, 1), 6),
    }


def _train_random_label(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    selected_param_map: dict[str, nn.Parameter],
    params: list[nn.Parameter],
    mask: dict[str, torch.Tensor],
    ddpm_scheduler: DDPMScheduler,
    forget_latents_all: torch.Tensor | None,
    forget_item_prompts: list[str] | None,
    remain_latents_all: torch.Tensor | None,
    remain_item_prompts: list[str] | None,
    erase_to_anchor: dict[str, str],
    tok_map: dict[str, torch.Tensor],
    random_label_schedule: list[tuple[torch.Tensor, ...]] | None,
) -> tuple[list[float], list[float]]:
    student = backbone.unet
    device = backbone.device
    num_train_t = int(getattr(ddpm_scheduler.config, "num_train_timesteps", 1000))
    optimizer = torch.optim.Adam(
        params, lr=hparams.lr, betas=(0.9, 0.999), eps=1e-8, foreach=hparams.foreach
    )

    losses: list[float] = []
    grad_norms: list[float] = []
    clip_max = float(hparams.max_grad_norm) if hparams.max_grad_norm is not None else float("inf")

    if random_label_schedule is not None:
        total_steps = len(random_label_schedule)
        for step_idx, item in enumerate(random_label_schedule):
            (
                f_lat,
                p_lat,
                f_cond,
                p_cond,
                t_f,
                n_f,
                r_lat,
                r_cond,
                t_r,
                n_r,
            ) = item
            optimizer.zero_grad(set_to_none=True)
            loss, stats = salun_random_label_step(
                student,
                ddpm_scheduler,
                forget_latents=f_lat.to(device=device, dtype=torch.float32),
                pseudo_latents=p_lat.to(device=device, dtype=torch.float32),
                forget_cond=f_cond.to(device=device, dtype=torch.float32),
                pseudo_cond=p_cond.to(device=device, dtype=torch.float32),
                t_forget=t_f.to(device=device, dtype=torch.long),
                noise_forget=n_f.to(device=device, dtype=torch.float32),
                remain_latents=r_lat.to(device=device, dtype=torch.float32),
                remain_cond=r_cond.to(device=device, dtype=torch.float32),
                t_remain=t_r.to(device=device, dtype=torch.long),
                noise_remain=n_r.to(device=device, dtype=torch.float32),
                alpha=hparams.alpha,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite SalUn loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, clip_max, error_if_nonfinite=True)
            apply_gradient_mask(selected_param_map, mask)
            optimizer.step()
            losses.append(stats["loss_total"])
            grad_norms.append(float(gnorm.item()))
        return losses, grad_norms

    assert forget_latents_all is not None and forget_item_prompts is not None
    assert remain_latents_all is not None and remain_item_prompts is not None

    n_forget = int(forget_latents_all.shape[0])
    n_remain = int(remain_latents_all.shape[0])
    step_gen = torch.Generator("cpu").manual_seed(spec.seed + 1000)
    steps_per_epoch = math.ceil(n_forget / hparams.batch_size)
    total_steps = hparams.epochs * steps_per_epoch

    step_counter = 0
    for epoch in range(hparams.epochs):
        rem_perm = torch.randperm(n_remain, generator=step_gen).tolist()
        rem_cursor = 0
        for start in range(0, n_forget, hparams.batch_size):
            end = min(start + hparams.batch_size, n_forget)
            bs_f = end - start
            f_lat = forget_latents_all[start:end].to(device=device, dtype=torch.float32)
            f_prompts = forget_item_prompts[start:end]
            p_prompts = [erase_to_anchor[p] for p in f_prompts]
            f_cond = torch.cat([tok_map[p] for p in f_prompts], dim=0).to(device=device, dtype=torch.float32)
            p_cond = torch.cat([tok_map[p] for p in p_prompts], dim=0).to(device=device, dtype=torch.float32)

            rem_idx: list[int] = []
            for _ in range(min(hparams.batch_size, n_remain)):
                if rem_cursor >= n_remain:
                    rem_perm = torch.randperm(n_remain, generator=step_gen).tolist()
                    rem_cursor = 0
                rem_idx.append(rem_perm[rem_cursor])
                rem_cursor += 1
            r_lat = remain_latents_all[rem_idx].to(device=device, dtype=torch.float32)
            r_cond = torch.cat([tok_map[remain_item_prompts[i]] for i in rem_idx], dim=0).to(
                device=device, dtype=torch.float32
            )

            t_f = torch.randint(0, num_train_t, (bs_f,), generator=step_gen, dtype=torch.long).to(device)
            n_f = torch.randn(f_lat.shape, generator=step_gen, dtype=torch.float32).to(device)
            t_r = torch.randint(
                0, num_train_t, (int(r_lat.shape[0]),), generator=step_gen, dtype=torch.long
            ).to(device)
            n_r = torch.randn(r_lat.shape, generator=step_gen, dtype=torch.float32).to(device)

            optimizer.zero_grad(set_to_none=True)
            loss, stats = salun_random_label_step(
                student,
                ddpm_scheduler,
                forget_latents=f_lat,
                pseudo_latents=f_lat,
                forget_cond=f_cond,
                pseudo_cond=p_cond,
                t_forget=t_f,
                noise_forget=n_f,
                remain_latents=r_lat,
                remain_cond=r_cond,
                t_remain=t_r,
                noise_remain=n_r,
                alpha=hparams.alpha,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite SalUn loss at epoch {epoch + 1}: {loss.item()}")
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, clip_max, error_if_nonfinite=True)
            apply_gradient_mask(selected_param_map, mask)
            optimizer.step()

            step_counter += 1
            gnorm_val = float(gnorm.item())
            losses.append(stats["loss_total"])
            grad_norms.append(gnorm_val)
            if step_counter == 1 or step_counter % 50 == 0 or step_counter == total_steps:
                log.info(
                    "SalUn (random_label) epoch %d/%d step %d/%d total=%.6f forget=%.6f remain=%.6f gnorm=%.4f",
                    epoch + 1,
                    hparams.epochs,
                    step_counter,
                    total_steps,
                    stats["loss_total"],
                    stats["loss_forget"],
                    stats["loss_remain"],
                    gnorm_val,
                )
    return losses, grad_norms


def _train_esd_masked(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    selected_param_map: dict[str, nn.Parameter],
    params: list[nn.Parameter],
    mask: dict[str, torch.Tensor],
    erase_prompts: list[str],
    anchor_prompts: list[str],
    tok_map: dict[str, torch.Tensor],
    esd_step_schedule: list[tuple[int, torch.Tensor, int]] | None,
) -> tuple[list[float], list[float]]:
    student = backbone.unet
    teacher = clone_frozen_unet(backbone)
    scheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config, sampling_steps=hparams.sampling_steps, device=backbone.device
    )
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
    optimizer = torch.optim.Adam(
        params, lr=hparams.lr, betas=(0.9, 0.999), eps=1e-8, foreach=hparams.foreach
    )

    rng = random.Random(spec.seed)
    lat_gen = torch.Generator("cpu").manual_seed(spec.seed + 2000)
    in_ch = int(student.config.in_channels)
    hw = int(student.config.sample_size)
    uncond_tok = tok_map[""]
    n_steps = len(esd_step_schedule) if esd_step_schedule is not None else int(hparams.iterations)
    clip_max = float(hparams.max_grad_norm) if hparams.max_grad_norm is not None else float("inf")

    losses: list[float] = []
    grad_norms: list[float] = []
    try:
        for step_idx in range(n_steps):
            scheduler.set_timesteps(hparams.sampling_steps, device=backbone.device)
            if esd_step_schedule is not None:
                stop_idx, z_T_raw, c_idx = esd_step_schedule[step_idx]
                z_T = z_T_raw.to(device=backbone.device, dtype=torch.float32) * scheduler.init_noise_sigma
            else:
                c_idx = 0 if len(erase_prompts) == 1 else rng.randrange(len(erase_prompts))
                stop_idx = rng.randrange(len(scheduler.timesteps))
                z_T = (
                    torch.randn((1, in_ch, hw, hw), generator=lat_gen, dtype=torch.float32).to(
                        backbone.device
                    )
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
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite SalUn (esd_masked) loss at step {step_idx + 1}: {loss.item()}")
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, clip_max, error_if_nonfinite=True)
            apply_gradient_mask(selected_param_map, mask)
            optimizer.step()

            loss_val = float(loss.detach().item())
            gnorm_val = float(gnorm.item())
            losses.append(loss_val)
            grad_norms.append(gnorm_val)
            if step_idx == 0 or (step_idx + 1) % 100 == 0 or step_idx + 1 == n_steps:
                log.info(
                    "SalUn (esd_masked) step %d/%d t=%d loss=%.6f grad_norm=%.4f",
                    step_idx + 1,
                    n_steps,
                    t_val,
                    loss_val,
                    gnorm_val,
                )
    finally:
        del teacher

    return losses, grad_norms


def run(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    mask_override: dict[str, torch.Tensor] | None = None,
    random_label_schedule: list[tuple[torch.Tensor, ...]] | None = None,
    esd_step_schedule: list[tuple[int, torch.Tensor, int]] | None = None,
) -> dict[str, Any]:
    """Compute/apply gradient saliency mask and fine-tune selected UNet weights via SalUn."""
    if not spec.erase:
        raise ValueError("SalUn requires at least one erase prompt")

    erase_prompts = _resolve_list_prompts(spec.erase, hparams.prompt_template)
    anchor_prompts = _resolve_anchors(erase_prompts, spec.anchor, hparams.prompt_template)
    remain_prompts = (
        _resolve_list_prompts(spec.preserve, hparams.prompt_template)
        if spec.preserve
        else list(anchor_prompts)
    )
    erase_to_anchor = dict(zip(erase_prompts, anchor_prompts))
    for folder, prompts in ((hparams.forget_data_dir, erase_prompts), (hparams.remain_data_dir, remain_prompts)):
        if folder is not None and len(set(prompts)) > 1:
            raise ValueError(f"SalUn cannot tell which of the {len(set(prompts))} prompts an image in {folder} shows; use one prompt per folder")

    # Encode all conditioning prompts while text_encoder stays frozen.
    unique_prompts = list(dict.fromkeys([""] + erase_prompts + anchor_prompts + remain_prompts))
    cond_all = backbone.encode(unique_prompts, grad=False).tokens.to(
        device=backbone.device, dtype=torch.float32
    )
    tok_map = {txt: cond_all[i : i + 1].detach() for i, txt in enumerate(unique_prompts)}
    uncond_tok = tok_map[""]

    ddpm_scheduler = DDPMScheduler.from_config(backbone.scheduler.config)
    if str(getattr(ddpm_scheduler.config, "prediction_type", "epsilon")) != "epsilon":
        raise ValueError(
            f"SalUn currently expects epsilon prediction_type, got {ddpm_scheduler.config.prediction_type}"
        )

    need_forget_latents = (mask_override is None) or (
        hparams.objective == "random_label" and random_label_schedule is None
    )
    need_remain_latents = hparams.objective == "random_label" and random_label_schedule is None

    forget_latents_all: torch.Tensor | None = None
    forget_item_prompts: list[str] | None = None
    remain_latents_all: torch.Tensor | None = None
    remain_item_prompts: list[str] | None = None

    if need_forget_latents:
        forget_latents_all, forget_item_prompts = _load_or_generate_latents(
            backbone,
            prompts=erase_prompts,
            num_images=hparams.num_forget_images,
            data_dir=hparams.forget_data_dir,
            image_size=hparams.image_size,
            sampling_steps=hparams.data_sampling_steps,
            guidance_scale=hparams.data_guidance_scale,
            sample_batch_size=hparams.data_batch_size,
            vae_scale_latents=hparams.vae_scale_latents,
            seed=spec.seed,
        )
    if need_remain_latents:
        if hparams.num_remain_images < 1 and hparams.remain_data_dir is None:
            raise ValueError("SalUn random_label requires num_remain_images >= 1 or remain_data_dir")
        remain_latents_all, remain_item_prompts = _load_or_generate_latents(
            backbone,
            prompts=remain_prompts,
            num_images=max(1, hparams.num_remain_images),
            data_dir=hparams.remain_data_dir,
            image_size=hparams.image_size,
            sampling_steps=hparams.data_sampling_steps,
            guidance_scale=hparams.data_guidance_scale,
            sample_batch_size=hparams.data_batch_size,
            vae_scale_latents=hparams.vae_scale_latents,
            seed=spec.seed + 50_000,
        )

    orig_unet_dtype = backbone.unet.dtype
    if orig_unet_dtype != torch.float32:
        backbone.unet.to(dtype=torch.float32)

    if mask_override is not None:
        all_keys = set(backbone.parameters("all").keys())
        missing = sorted(all_keys - set(mask_override.keys()))
        if missing:
            raise KeyError(f"mask_override missing UNet keys: {missing[:5]}")
        mask = {k: (v.detach().cpu() != 0) for k, v in mask_override.items()}
        mask_stats = {
            "threshold": float(hparams.mask_threshold),
            "n_batches": 0,
            "total_elements": sum(int(v.numel()) for v in mask.values()),
            "active_elements": sum(int((v != 0).sum().item()) for v in mask.values()),
        }
    else:
        assert forget_latents_all is not None and forget_item_prompts is not None
        batched_lats, batched_conds = _make_latent_batches(
            forget_latents_all, forget_item_prompts, tok_map, hparams.mask_batch_size
        )
        mask_gen = torch.Generator("cpu").manual_seed(spec.seed + 100)
        mask, mask_stats = compute_unet_saliency_mask(
            backbone,
            ddpm_scheduler,
            forget_latents=batched_lats,
            forget_conds=batched_conds,
            uncond_tokens=uncond_tok,
            guidance_scale=hparams.mask_guidance_scale,
            threshold=hparams.mask_threshold,
            per_sample_timestep=hparams.mask_per_sample_timestep,
            generator=mask_gen,
        )
        log.info(
            "SalUn mask ready: active=%d/%d (%.2f%%)",
            mask_stats["active_elements"],
            mask_stats["total_elements"],
            100.0 * mask_stats["active_elements"] / max(mask_stats["total_elements"], 1),
        )

    selected_keys, params = configure_trainable_params(backbone, hparams.selector)
    all_param_map = backbone.parameters("all")
    selected_param_map = {k: all_param_map[k] for k in selected_keys}
    before_cpu = snapshot_parameters_cpu(backbone)
    student = backbone.unet
    if hparams.gradient_checkpointing:
        student.enable_gradient_checkpointing()

    try:
        if hparams.objective == "random_label":
            losses, grad_norms = _train_random_label(
                backbone,
                spec,
                hparams,
                log,
                selected_param_map=selected_param_map,
                params=params,
                mask=mask,
                ddpm_scheduler=ddpm_scheduler,
                forget_latents_all=forget_latents_all,
                forget_item_prompts=forget_item_prompts,
                remain_latents_all=remain_latents_all,
                remain_item_prompts=remain_item_prompts,
                erase_to_anchor=erase_to_anchor,
                tok_map=tok_map,
                random_label_schedule=random_label_schedule,
            )
        else:
            losses, grad_norms = _train_esd_masked(
                backbone,
                spec,
                hparams,
                log,
                selected_param_map=selected_param_map,
                params=params,
                mask=mask,
                erase_prompts=erase_prompts,
                anchor_prompts=anchor_prompts,
                tok_map=tok_map,
                esd_step_schedule=esd_step_schedule,
            )
    finally:
        if hparams.gradient_checkpointing:
            student.disable_gradient_checkpointing()
        student.eval()
        student.requires_grad_(False)

    edit_summary = summarize_parameter_edits(before_cpu, backbone, selected_keys)
    mask_summary = _verify_mask_invariance(before_cpu, backbone, selected_keys, mask)

    if orig_unet_dtype != torch.float32:
        student.to(dtype=orig_unet_dtype)

    n_params_trainable = sum(p.numel() for p in params)
    return {
        "edited": selected_keys,
        "metrics": {
            "objective": hparams.objective,
            "selector": hparams.selector,
            "mask_threshold": float(hparams.mask_threshold),
            "n_steps": len(losses),
            "n_trainable_params": n_params_trainable,
            "loss_first": round(losses[0], 8) if losses else 0.0,
            "loss_last": round(losses[-1], 8) if losses else 0.0,
            "loss_mean": round(sum(losses) / len(losses), 8) if losses else 0.0,
            "grad_norm_last": round(grad_norms[-1], 6) if grad_norms else 0.0,
            **edit_summary,
            **mask_summary,
        },
    }
