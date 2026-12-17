# MIT License — Copyright (c) 2026 CEUniverse authors
"""FMN (Forget-Me-Not: Learning to Forget in Text-to-Image Diffusion Models).

Clean-room reimplementation of FMN (Zhang et al., CVPRW 2024; upstream
``SHI-Labs/Forget-Me-Not/src/train_attn.py``) using
``capture_differentiable_attention`` without disk checkpoints, tokenizer vocab
resizing, or upstream ``UnboundLocalError``/infinite-loop bugs.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.salun import _load_or_generate_latents
from ceu.ops.attention import capture_differentiable_attention
from ceu.ops.params import (
    TrainParamSelector,
    configure_trainable_params,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}


class HParams(BaseModel):
    """Defaults of the authors' ``configs/attn.yaml``, except ``use_ti``."""

    only_optimize_ca: bool = False
    selector: TrainParamSelector = "full"
    lr: float = Field(default=2e-6, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    attn_steps: int = Field(default=35, ge=1)
    # The authors' clip call gets an iterator that is already used up, so their runs are not clipped.
    max_grad_norm: float = Field(default=0.0, ge=0.0)
    use_pooler: bool = True  # also push down the attention on every end-of-text position
    use_ti: bool = False
    ti_steps: int = Field(default=20, ge=1)
    ti_lr: float = Field(default=1e-3, gt=0.0)
    ti_weight_decay: float = Field(default=0.1, ge=0.0)
    n_ti_tokens: int = Field(default=4, ge=1)
    # About ten images of the concept; generated unless image_dir is set.
    num_images: int = Field(default=10, ge=1)
    image_dir: str | None = None
    exemplar_ddim_steps: int = Field(default=50, ge=1)
    exemplar_guidance_scale: float = 7.5
    resolution: int | None = Field(default=None, ge=8)
    prompt_templates: list[str] = Field(default=["a photo of {}"], min_length=1)  # style: "a photo in the style of {}"


def find_concept_token_mask(tokenizer: Any, prompt: str, concept: str) -> torch.BoolTensor:
    """Locate token positions of ``concept`` inside tokenized ``prompt`` as ``[1, seq_len]`` mask."""
    max_len = int(getattr(tokenizer, "model_max_length", 77))
    prompt_enc = tokenizer(
        [prompt],
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
    )
    prompt_ids = prompt_enc.input_ids[0].tolist()
    concept_ids = tokenizer.encode(concept, add_special_tokens=False)

    mask = [False] * len(prompt_ids)
    matched = False
    if concept_ids:
        k = len(concept_ids)
        for i in range(0, len(prompt_ids) - k + 1):
            if prompt_ids[i : i + k] == concept_ids:
                for j in range(i, i + k):
                    mask[j] = True
                matched = True

    if not matched:
        # Fallback: locate non-special tokens before first EOS if BPE merged with boundary space
        bos_id = getattr(tokenizer, "bos_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        special = {x for x in (bos_id, eos_id, pad_id) if x is not None}
        active = [idx for idx, tid in enumerate(prompt_ids) if tid not in special]
        for idx in active[-max(1, len(concept_ids)) :]:
            mask[idx] = True

    return torch.tensor(mask, dtype=torch.bool).unsqueeze(0)


def compute_fmn_attention_loss(
    captured_probs: dict[str, torch.Tensor],
    concept_positions: torch.BoolTensor,
) -> torch.Tensor:
    """Frobenius/L2 norm over cross-attention probabilities targeting ``concept_positions``."""
    selected: list[torch.Tensor] = []
    # concept_positions: [B, seq_len] -> broadcast over [B, heads, q_len, seq_len]
    pos = concept_positions.to(dtype=torch.bool)
    for probs in captured_probs.values():
        b, h, q, k = probs.shape
        mask = pos[:, None, None, :].expand(b, h, q, k)
        picked = probs.masked_select(mask)
        if picked.numel() > 0:
            selected.append(picked)
    if not selected:
        raise RuntimeError("FMN captured zero concept attention entries.")
    return torch.cat(selected, dim=0).norm(p=2)


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute Forget-Me-Not attention resteering across ``spec.erase`` concepts."""
    if not spec.erase:
        raise ValueError("FMN requires at least one concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    selector_eff: TrainParamSelector = "xattn" if hp.only_optimize_ca else hp.selector
    trainable_names, trainable_params = configure_trainable_params(backbone, selector_eff)
    if not trainable_params:
        raise RuntimeError(f"FMN selector {selector_eff!r} matched zero UNet parameters.")

    noise_scheduler = DDPMScheduler.from_config(backbone.scheduler.config)
    num_train_steps = int(getattr(noise_scheduler.config, "num_train_timesteps", 1000))
    lat_h, _ = _latent_hw(backbone, hp.resolution)
    image_size = lat_h * 2 ** (len(backbone.vae.config.block_out_channels) - 1)
    eos_id = backbone.tokenizer.eos_token_id

    def _pick(images: torch.Tensor) -> torch.Tensor:
        i = int(torch.randint(0, len(images), (1,), generator=gen, device=backbone.device))
        return images[i : i + 1].to(device=backbone.device, dtype=backbone.dtype)

    # Build paired (prompt, emb, mask, image_latents, tok_embeds, tok_ids, tok_att_mask) entries
    pairs: list[tuple[str, torch.Tensor, torch.BoolTensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for concept in spec.erase:
            exemplars, _ = _load_or_generate_latents(
                backbone,
                prompts=[hp.prompt_templates[0].format(concept)],
                num_images=hp.num_images,
                data_dir=hp.image_dir,
                image_size=image_size,
                sampling_steps=hp.exemplar_ddim_steps,
                guidance_scale=hp.exemplar_guidance_scale,
                sample_batch_size=4,
                vae_scale_latents=True,
                seed=spec.seed,
            )
            for tpl in hp.prompt_templates:
                prompt = tpl.format(concept)
                tok_embeds, enc_ids, att_mask = backbone.token_embeddings([prompt])
                mask = find_concept_token_mask(backbone.tokenizer, prompt, concept).to(backbone.device)
                if hp.use_pooler:
                    mask = mask | (enc_ids == eos_id)
                emb = backbone.encode([prompt]).tokens
                pairs.append((prompt, emb, mask, exemplars, tok_embeds, enc_ids, att_mask))

    if hp.use_ti and len(spec.erase) > 1:
        raise ValueError("FMN learns one textual inversion: use_ti needs a single erase concept")
    # Optional Stage 1: in-memory Textual Inversion surrogate tokens per concept (without vocab resize)
    if hp.use_ti:
        first_prompt, _e0, first_mask, first_lat, base_tok, first_ids, first_att = pairs[0]
        hidden_dim = int(base_tok.shape[-1])
        ti_delta = torch.zeros(
            (1, hp.n_ti_tokens, hidden_dim),
            device=backbone.device,
            dtype=base_tok.dtype,
            requires_grad=True,
        )
        opt_ti = torch.optim.AdamW([ti_delta], lr=hp.ti_lr, weight_decay=hp.ti_weight_decay)
        backbone.unet.eval()
        for _ in range(hp.ti_steps):
            opt_ti.zero_grad(set_to_none=True)
            positions = torch.nonzero(first_mask[0], as_tuple=False).flatten()
            if positions.numel() > 0:
                slot = min(int(positions[0].item()), base_tok.shape[1] - hp.n_ti_tokens)
                mod_tok = base_tok.clone()
                mod_tok[:, slot : slot + hp.n_ti_tokens, :] = (
                    base_tok[:, slot : slot + hp.n_ti_tokens, :] + ti_delta
                )
            else:
                mod_tok = base_tok
            cond_ti = backbone.encode_from_embeddings(mod_tok, first_ids, first_att).tokens
            ti_lat = _pick(first_lat)
            noise = torch.randn(ti_lat.shape, generator=gen, device=backbone.device, dtype=backbone.dtype)
            t_i = torch.randint(0, num_train_steps, (1,), generator=gen, device=backbone.device)
            noisy = noise_scheduler.add_noise(ti_lat, noise, t_i)
            pred = backbone.unet(noisy, t_i, encoder_hidden_states=cond_ti).sample
            loss_ti = F.mse_loss(pred, noise)
            loss_ti.backward()
            opt_ti.step()
        # Refresh concept prompt embeddings with learned TI offset where applicable
        with torch.no_grad():
            refreshed: list[tuple[str, torch.Tensor, torch.BoolTensor, torch.Tensor]] = []
            for prompt, emb, mask, ex_lat, p_tok, ids, att in pairs:
                positions = torch.nonzero(mask[0], as_tuple=False).flatten()
                if positions.numel() > 0:
                    slot = min(int(positions[0].item()), p_tok.shape[1] - hp.n_ti_tokens)
                    mod_tok = p_tok.clone()
                    mod_tok[:, slot : slot + hp.n_ti_tokens, :] = (
                        p_tok[:, slot : slot + hp.n_ti_tokens, :] + ti_delta.detach()
                    )
                    new_emb = backbone.encode_from_embeddings(mod_tok, ids, att).tokens
                else:
                    new_emb = emb
                refreshed.append((prompt, new_emb, mask, ex_lat))
        pairs_stage2 = refreshed
    else:
        pairs_stage2 = [(p, e, m, l) for (p, e, m, l, _t, _ids, _att) in pairs]

    # Stage 2: Attention resteering
    optimizer = torch.optim.AdamW(trainable_params, lr=hp.lr, weight_decay=hp.weight_decay)
    loss_history: list[float] = []
    backbone.unet.train()

    logger.info(
        "FMN start | concepts=%s selector=%s attn_steps=%d n_pairs=%d",
        spec.erase,
        selector_eff,
        hp.attn_steps,
        len(pairs_stage2),
    )

    with capture_differentiable_attention(backbone.unet, cross_only=True) as captured:
        for step in range(hp.attn_steps):
            optimizer.zero_grad(set_to_none=True)
            captured.clear()

            idx = int(torch.randint(0, len(pairs_stage2), (1,), generator=gen, device=backbone.device).item())
            _prompt, text_emb, concept_mask, images = pairs_stage2[idx]
            ex_lat = _pick(images)
            noise = torch.randn(ex_lat.shape, generator=gen, device=backbone.device, dtype=backbone.dtype)
            timesteps = torch.randint(0, num_train_steps, (1,), generator=gen, device=backbone.device).long()
            noisy_latents = noise_scheduler.add_noise(ex_lat, noise, timesteps)

            _ = backbone.unet(noisy_latents, timesteps, encoder_hidden_states=text_emb).sample
            loss = compute_fmn_attention_loss(captured, concept_mask)
            loss.backward()
            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=hp.max_grad_norm)
            optimizer.step()
            loss_history.append(float(loss.detach().item()))

    backbone.unet.eval()
    edited_keys = list(trainable_names)
    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "loss_mean": sum(loss_history) / len(loss_history),
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
