# MIT License — Copyright (c) 2026 CEUniverse authors
"""STEREO (Search Thoroughly Enough, Robustly Erase Once).

Clean-room reimplementation of STEREO (Srivatsan et al., CVPR 2025; upstream
``erase-eval/train_methods/train_stereo.py``) with APG (Adaptive Projected
Guidance), in-memory Concept Inversion adversarial discovery (no tokenizer
vocab mutation or disk saves), fixing upstream duplicate-kwarg ``SyntaxError``.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import sample_until_step
from ceu.methods.salun import _load_or_generate_latents
from ceu.ops.params import (
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    load_released_weights,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters of STEREO (official repo: koushiksrivats/robust-concept-erasing)."""

    model_config = ConfigDict(extra="forbid")

    selector: TrainParamSelector = "noxattn"
    n_ste_iters: int = Field(default=4, ge=1)
    ste_steps: int = Field(default=50, ge=1)
    ci_steps: int = Field(default=40, ge=1)
    reo_steps: int = Field(default=200, ge=1)
    ste_lr: float = Field(default=5e-6, gt=0.0)
    ci_lr: float = Field(default=5e-3, gt=0.0)
    reo_lr: float = Field(default=2e-5, gt=0.0)
    negative_guidance: float = Field(default=2.0, gt=1.0)  # at 1.0 the stage 1 target equals the model's own output
    compositional_guidance_scale: float = 2.0
    apg_eta: float = 1.0
    apg_norm_threshold: float = Field(default=0.0, ge=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    num_of_adv_concepts: int = Field(default=4, ge=0)
    # One token, e.g. person, object or art.
    initializer_prompt: str = "object"
    learnable_property: Literal["object", "style"] = "object"  # which prompt templates the inversion uses
    gallery_prompt: str | None = None  # images the attack must reproduce; default "a photo of <concept>"
    num_gallery_images: int = Field(default=500, ge=1)
    gallery_sampling_steps: int = Field(default=50, ge=1)
    gallery_dir: str | None = None
    resolution: int | None = Field(default=None, ge=8)
    # The authors' released UNet (.pt state dict). If set, it is loaded as is: nothing is trained and erase, anchor and
    # preserve have no effect.
    pretrained_path: str | None = None


def project_parallel_orthogonal(v0: torch.Tensor, v1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose ``v0`` into parallel and orthogonal components relative to ``v1`` in float64."""
    dtype = v0.dtype
    v0_64 = v0.to(torch.float64)
    v1_n = F.normalize(v1.to(torch.float64), dim=[-1, -2, -3])
    v0_parallel = (v0_64 * v1_n).sum(dim=[-1, -2, -3], keepdim=True) * v1_n
    v0_orthogonal = v0_64 - v0_parallel
    return v0_parallel.to(dtype), v0_orthogonal.to(dtype)


def normalized_guidance(
    pred_cond: torch.Tensor,
    pred_uncond: torch.Tensor,
    guidance_scale: float,
    *,
    eta: float = 1.0,
    norm_threshold: float = 0.0,
) -> torch.Tensor:
    """APG negative-guidance formulation (``train_stereo.py:48-70``)."""
    diff = pred_cond - pred_uncond
    if norm_threshold > 0:
        diff_norm = diff.norm(p=2, dim=[-1, -2, -3], keepdim=True).clamp_min(1e-12)
        scale_factor = torch.minimum(torch.ones_like(diff_norm), float(norm_threshold) / diff_norm)
        diff = diff * scale_factor
    diff_par, diff_orth = project_parallel_orthogonal(diff, pred_cond)
    norm_upd = diff_orth + float(eta) * diff_par
    return pred_cond - (float(guidance_scale) - 1.0) * norm_upd


def normalized_compositional_guidance(
    pred_conds: list[torch.Tensor],
    pred_uncond: torch.Tensor,
    guidance_scales: list[float],
    *,
    eta: float = 1.0,
    norm_threshold: float = 0.0,
) -> torch.Tensor:
    """APG compositional guidance balancing multiple negative and anchor terms."""
    pos_upd = torch.zeros_like(pred_uncond)
    neg_upd = torch.zeros_like(pred_uncond)
    pos_cnt = 0
    neg_cnt = 0
    for pred_c, gs in zip(pred_conds, guidance_scales):
        diff = pred_c - pred_uncond
        if norm_threshold > 0:
            diff_norm = diff.norm(p=2, dim=[-1, -2, -3], keepdim=True).clamp_min(1e-12)
            diff = diff * torch.minimum(torch.ones_like(diff_norm), float(norm_threshold) / diff_norm)
        diff_par, diff_orth = project_parallel_orthogonal(diff, pred_c)
        upd = diff_orth + float(eta) * diff_par
        if gs > 0:
            pos_upd = pos_upd + (float(gs) - 1.0) * upd
            pos_cnt += 1
        else:
            neg_upd = neg_upd + (float(gs) - 1.0) * upd
            neg_cnt += 1
    if pos_cnt > 0:
        pos_upd = pos_upd / float(pos_cnt)
    if neg_cnt > 0:
        neg_upd = neg_upd / float(neg_cnt)
    return pred_uncond + pos_upd + neg_upd


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


# Prompt templates of Textual Inversion (rinongal/textual_inversion, MIT), also used by STEREO and ReCARE.
_INVERSION_TEMPLATES: dict[str, tuple[str, ...]] = {
    "object": (
        "a photo of a {}",
        "a rendering of a {}",
        "a cropped photo of the {}",
        "the photo of a {}",
        "a photo of a clean {}",
        "a photo of a dirty {}",
        "a dark photo of the {}",
        "a photo of my {}",
        "a photo of the cool {}",
        "a close-up photo of a {}",
        "a bright photo of the {}",
        "a cropped photo of a {}",
        "a photo of the {}",
        "a good photo of the {}",
        "a photo of one {}",
        "a close-up photo of the {}",
        "a rendition of the {}",
        "a photo of the clean {}",
        "a rendition of a {}",
        "a photo of a nice {}",
        "a good photo of a {}",
        "a photo of the nice {}",
        "a photo of the small {}",
        "a photo of the weird {}",
        "a photo of the large {}",
        "a photo of a cool {}",
        "a photo of a small {}",
    ),
    "style": (
        "a painting in the style of {}",
        "a rendering in the style of {}",
        "a cropped painting in the style of {}",
        "the painting in the style of {}",
        "a clean painting in the style of {}",
        "a dirty painting in the style of {}",
        "a dark painting in the style of {}",
        "a picture in the style of {}",
        "a cool painting in the style of {}",
        "a close-up painting in the style of {}",
        "a bright painting in the style of {}",
        "a cropped painting in the style of {}",
        "a good painting in the style of {}",
        "a close-up painting in the style of {}",
        "a rendition in the style of {}",
        "a nice painting in the style of {}",
        "a small painting in the style of {}",
        "a weird painting in the style of {}",
        "a large painting in the style of {}",
    ),
}


def discover_adversarial_embeddings(
    backbone: Backbone,
    gallery: torch.Tensor,
    *,
    erase_embs: list[torch.Tensor],
    emb_0: torch.Tensor,
    selector: TrainParamSelector,
    rounds: int,
    erase_steps: int,
    erase_lr: float,
    inversion_steps: int,
    inversion_lr: float,
    negative_guidance: float,
    ddim_steps: int,
    start_guidance: float,
    initializer: str,
    learnable_property: str,
    gen: torch.Generator,
    apg_eta: float = 1.0,
    apg_norm_threshold: float = 0.0,
) -> tuple[list[torch.Tensor], list[float]]:
    """Erase the concept, then invert one token that brings it back; repeat on the token found. Shared with ReCARE.

    ``gallery`` holds VAE latents of images of the concept; each round uses its own part. The UNet is left erased, so
    the caller must restore it. Returns one encoded prompt per round (the bare token) and the erase losses.
    """
    unet, device = backbone.unet, backbone.device
    dtype = next(unet.parameters()).dtype
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    n_train = int(scheduler.config.num_train_timesteps)
    prompts = [initializer, *(t.format(initializer) for t in _INVERSION_TEMPLATES[learnable_property])]
    with torch.no_grad():
        tok, ids, att = backbone.token_embeddings(prompts)
    tok = tok.detach().to(torch.float32)
    init_id = int(ids[0, 1])
    if int(ids[0, 2]) != backbone.tokenizer.eos_token_id:
        raise ValueError(f"The initializer must be a single token, got {initializer!r}.")
    slots = [max(i for i, x in enumerate(row) if x == init_id) for row in ids.tolist()]

    def encode(row: int, vec: torch.Tensor) -> torch.Tensor:
        k = slots[row]
        e = torch.cat([tok[row : row + 1, :k], vec, tok[row : row + 1, k + 1 :]], dim=1)
        e = e.to(backbone.text_encoder.dtype)
        return backbone.encode_from_embeddings(e, ids[row : row + 1], att[row : row + 1]).tokens.to(dtype)

    def draw(high: int, low: int = 0) -> int:
        return int(torch.randint(low, high, (1,), generator=gen, device=device))

    _, params = configure_trainable_params(backbone, selector)
    teacher = clone_frozen_unet(backbone)
    current, found, losses = list(erase_embs), [], []
    for r in range(rounds):
        teacher.load_state_dict(unet.state_dict())  # targets come from the weights at the start of the round
        opt = torch.optim.AdamW(params, lr=erase_lr)
        unet.train()
        for _ in range(erase_steps):
            opt.zero_grad(set_to_none=True)
            emb = current[draw(len(current))]
            t_idx = draw(max(2, ddim_steps - 1), 1)
            with torch.no_grad():
                scheduler.set_timesteps(ddim_steps, device=device)
                z = torch.randn((1, *gallery.shape[1:]), generator=gen, device=device, dtype=dtype) * scheduler.init_noise_sigma
                z = sample_until_step(
                    unet, scheduler, z, emb_0, emb, until=t_idx, ddim_steps=ddim_steps, guidance_scale=start_guidance
                )
                scheduler.set_timesteps(n_train, device=device)
                t = scheduler.timesteps[min(int(t_idx / ddim_steps * n_train), n_train - 1)]
                target = normalized_guidance(
                    teacher(z, t, encoder_hidden_states=emb).sample,
                    teacher(z, t, encoder_hidden_states=emb_0).sample,
                    negative_guidance,
                    eta=apg_eta,
                    norm_threshold=apg_norm_threshold,
                )
            loss = F.mse_loss(unet(z, t, encoder_hidden_states=emb).sample.float(), target.float())
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))

        unet.eval()
        unet.requires_grad_(False)
        part = gallery[r::rounds]
        vec = torch.nn.Parameter(tok[:1, 1:2].clone())
        opt = torch.optim.AdamW([vec], lr=inversion_lr)
        for _ in range(inversion_steps):
            opt.zero_grad(set_to_none=True)
            i = draw(len(part))
            x0 = part[i : i + 1].to(device=device, dtype=dtype)
            noise = torch.randn(x0.shape, generator=gen, device=device, dtype=dtype)
            t = torch.randint(0, n_train - 1, (1,), generator=gen, device=device)
            noisy = backbone._ddpm_scheduler.add_noise(x0, noise, t)
            pred = unet(noisy, t, encoder_hidden_states=encode(draw(len(prompts), 1), vec)).sample
            F.mse_loss(pred.float(), noise.float()).backward()
            opt.step()
        with torch.no_grad():
            found.append(encode(0, vec).detach())
        current = [found[-1]]
        for q in params:
            q.requires_grad_(True)
    return found, losses


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute STEREO 2-stage (STE adversarial discovery + REO compositional unlearning)."""
    if not spec.erase:
        raise ValueError("STEREO requires at least one concept in spec.erase.")
    if hp.pretrained_path is not None:
        return load_released_weights(backbone, backbone.unet, hp.pretrained_path, "unet")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    anchor_str = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor[0] if spec.anchor else "")
    with torch.no_grad():
        emb_0 = backbone.encode([anchor_str]).tokens
        base_erase_embs = [backbone.encode([w]).tokens for w in spec.erase]
        preserve_list = list(spec.preserve) if spec.preserve else ["a photo of a tree", "a landscape painting"]
        anchor_embs = [backbone.encode([p]).tokens for p in preserve_list]

    # Images of the concept from the original model; each round inverts its own part of them.
    vae_factor = 2 ** (len(backbone.vae.config.block_out_channels) - 1)
    gallery, _ = _load_or_generate_latents(
        backbone,
        prompts=[hp.gallery_prompt] if hp.gallery_prompt else [f"a photo of {w}" for w in spec.erase],
        num_images=max(hp.num_gallery_images, hp.n_ste_iters),
        data_dir=hp.gallery_dir,
        image_size=lat_h * vae_factor,
        sampling_steps=hp.gallery_sampling_steps,
        guidance_scale=7.5,
        sample_batch_size=8,
        vae_scale_latents=True,
        seed=spec.seed,
    )
    discovered_adv_embs, ste_losses = discover_adversarial_embeddings(
        backbone,
        gallery,
        erase_embs=base_erase_embs,
        emb_0=emb_0,
        selector=hp.selector,
        rounds=hp.n_ste_iters,
        erase_steps=hp.ste_steps,
        erase_lr=hp.ste_lr,
        inversion_steps=hp.ci_steps,
        inversion_lr=hp.ci_lr,
        negative_guidance=hp.negative_guidance,
        ddim_steps=hp.ddim_steps,
        start_guidance=hp.start_guidance,
        initializer=hp.initializer_prompt,
        learnable_property=hp.learnable_property,
        gen=gen,
        apg_eta=hp.apg_eta,
        apg_norm_threshold=hp.apg_norm_threshold,
    )

    # Restore clean base UNet before Stage 2 (Robustly Erase Once)
    with torch.no_grad():
        for full_k, param in backbone.parameters("all").items():
            param.copy_(base_snapshot_cpu[full_k].to(device=param.device, dtype=param.dtype))

    teacher = clone_frozen_unet(backbone)
    trainable_names, trainable_params = configure_trainable_params(backbone, hp.selector)
    opt_reo = torch.optim.AdamW(trainable_params, lr=hp.reo_lr)

    all_erase_embs = list(base_erase_embs)
    if hp.num_of_adv_concepts > 0:
        all_erase_embs.extend(discovered_adv_embs[: hp.num_of_adv_concepts])

    neg_scales = [-float(hp.compositional_guidance_scale)] * len(all_erase_embs)
    combined_scales = [*neg_scales, float(hp.compositional_guidance_scale)]  # one anchor per step

    reo_losses: list[float] = []
    backbone.unet.train()
    logger.info(
        "STEREO REO stage | erase_embs=%d (adv=%d) anchor_embs=%d steps=%d",
        len(all_erase_embs),
        len(all_erase_embs) - len(base_erase_embs),
        len(anchor_embs),
        hp.reo_steps,
    )

    for _step in range(hp.reo_steps):
        opt_reo.zero_grad(set_to_none=True)
        t_idx = int(torch.randint(1, max(2, hp.ddim_steps - 1), (1,), generator=gen, device=backbone.device).item())
        e_idx = int(torch.randint(0, len(all_erase_embs), (1,), generator=gen, device=backbone.device).item())
        target_emb = all_erase_embs[e_idx]

        scheduler.set_timesteps(hp.ddim_steps, device=backbone.device)
        noise_r = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype) * scheduler.init_noise_sigma
        with torch.no_grad():
            z_r = sample_until_step(
                backbone.unet,
                scheduler,
                noise_r,
                emb_0,
                target_emb,
                until=t_idx,
                ddim_steps=hp.ddim_steps,
                guidance_scale=hp.start_guidance,
            )
            scheduler.set_timesteps(num_train_steps, device=backbone.device)
            t_step = scheduler.timesteps[min(int(t_idx / float(hp.ddim_steps) * num_train_steps), num_train_steps - 1)]
            anchor_emb = anchor_embs[int(torch.randint(0, len(anchor_embs), (1,), generator=gen, device=backbone.device))]
            neu_l = teacher(z_r, t_step, encoder_hidden_states=emb_0).sample
            cond_preds = [
                teacher(z_r, t_step, encoder_hidden_states=e_item).sample
                for e_item in (*all_erase_embs, anchor_emb)
            ]
            comp_target = normalized_compositional_guidance(
                cond_preds,
                neu_l,
                combined_scales,
                eta=hp.apg_eta,
                norm_threshold=hp.apg_norm_threshold,
            )

        neg_l = backbone.unet(z_r, t_step, encoder_hidden_states=target_emb).sample
        loss_reo = F.mse_loss(neg_l, comp_target)
        loss_reo.backward()
        opt_reo.step()
        reo_losses.append(float(loss_reo.detach().item()))

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "n_discovered_adv": len(discovered_adv_embs),
            "ste_loss_mean": sum(ste_losses) / len(ste_losses),
            "reo_loss_initial": reo_losses[0],
            "reo_loss_final": reo_losses[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
