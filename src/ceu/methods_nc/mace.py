# Adapted from MACE (Lu et al., CVPR 2024, arXiv:2403.06135; upstream https://github.com/Shilin-LU/MACE).
# NOTICE: MACE is governed by the NTUITIVE Dual License Agreement (NTU, Non-Commercial Use Only).
# Strictly isolated in src/ceu/methods_nc/ away from MIT-licensed CEUniverse core modules.
"""MACE: Mass Concept Erasure (Stage 1 CFR, Stage 2 per-concept K/V LoRA, Stage 3 CFR fusion)."""
from __future__ import annotations

import logging
import math
import random
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import TextCond
from ceu.ops.attention import capture_differentiable_attention
from ceu.ops.lora import install_kv_lora_wrappers, remove_kv_lora_wrappers
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}

_OBJECT_AUG_TEMPLATES: tuple[str, ...] = (
    "{} in a photo",
    "A photo of {}",
    "An image of {}",
    "A snapshot of {}",
    "A photograph showcasing {}",
    "An illustration of {}",
    "Detailed portrait of {}",
    "A painting of {}",
)

_STYLE_AUG_TEMPLATES: tuple[str, ...] = (
    "An artwork by {}",
    "Art piece by {}",
    "A beautiful painting by {}",
    "An art in {}'s style",
    "A sketch by {}",
    "A drawing by {}",
    "Famous painting of {}",
    "Vibrant reproduction of artwork by {}",
)


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lamb: float = Field(default=0.5, ge=0.0)
    train_preserve_scale: float = Field(default=1.0, ge=0.0)
    fuse_preserve_scale: float = Field(default=1e-3, ge=0.0)
    preserve_weight: float = Field(default=1.0, ge=0.0)
    prior_cache_path: str | None = None
    domain_cache_path: str | None = None
    all_words: bool = False
    augment_prompts: bool = True
    concept_type: Literal["object", "style"] = "object"
    num_aug_prompts: int = Field(default=8, ge=1)
    lora_rank: int = Field(default=1, ge=1)
    lora_steps: int = Field(default=50, ge=0)
    batch_size: int = Field(default=1, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    importance_sampling: bool = True
    importance_temp: float = Field(default=0.05, gt=0.0)
    include_eot_in_concept_mask: bool = True
    with_to_k: bool = True


def mace_projection_layers(backbone: Any, *, with_to_k: bool = True) -> list[nn.Module]:
    """Return cross-attention layers in MACE canonical order: [all to_v] + [all to_k]."""
    ca_layers = backbone.cross_attn_layers()
    layers: list[nn.Module] = [layer.to_v for layer in ca_layers]
    if with_to_k:
        layers.extend(layer.to_k for layer in ca_layers)
    return layers


def find_matching_indices(old: list[int], new: list[int]) -> tuple[list[int], list[int]]:
    """Find common prefix and suffix token indices between two token ID lists."""
    start_common = 0
    for a, b in zip(old, new):
        if a == b:
            start_common += 1
        else:
            break

    end_old = len(old) - 1
    end_new = len(new) - 1
    while end_old >= start_common and end_new >= start_common:
        if old[end_old] == new[end_new]:
            end_old -= 1
            end_new -= 1
        else:
            break

    old_idx = list(range(start_common)) + list(range(end_old + 1, len(old)))
    new_idx = list(range(start_common)) + list(range(end_new + 1, len(new)))
    return old_idx, new_idx


def _extended_aligned_indices(
    old_ids: list[int], new_ids: list[int], max_length: int = 77
) -> tuple[list[int], list[int]]:
    old_idx, new_idx = find_matching_indices(old_ids, new_ids)
    if not old_idx:
        old_idx = [0]
    if not new_idx:
        new_idx = [0]
    if old_idx[-1] >= new_idx[-1]:
        ext_old = old_idx + list(range(old_idx[-1] + 1, max_length))
        ext_new = new_idx + list(
            range(new_idx[-1] + 1, max_length - (old_idx[-1] - new_idx[-1]))
        )
    else:
        ext_new = new_idx + list(range(new_idx[-1] + 1, max_length))
        ext_old = old_idx + list(
            range(old_idx[-1] + 1, max_length - (new_idx[-1] - old_idx[-1]))
        )
    n = min(len(ext_old), len(ext_new), max_length)
    return ext_old[:n], ext_new[:n]


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor.strip()
        return [a] * len(spec.erase)
    if len(spec.anchor) == 0:
        return [""] * len(spec.erase)
    if len(spec.anchor) == 1:
        return [spec.anchor[0].strip()] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return [str(x).strip() for x in spec.anchor]
    raise ValueError(
        f"anchor length ({len(spec.anchor)}) must be 0, 1, or match erase length ({len(spec.erase)})"
    )


def _expand_prompt_pairs(
    erase_concept: str,
    anchor_concept: str,
    *,
    augment: bool,
    concept_type: Literal["object", "style"],
    num_prompts: int,
) -> list[tuple[str, str]]:
    if not augment:
        return [(erase_concept, anchor_concept)]
    templates = _STYLE_AUG_TEMPLATES if concept_type == "style" else _OBJECT_AUG_TEMPLATES
    selected = templates[: max(1, min(num_prompts, len(templates)))]
    out: list[tuple[str, str]] = []
    for tpl in selected:
        old_p = tpl.format(erase_concept)
        new_p = tpl.format(anchor_concept) if anchor_concept else "a generic scene"
        out.append((old_p, new_p))
    return out


@torch.no_grad()
def prepare_cfr_pairs(
    backbone: Any,
    projection_layers: list[nn.Module],
    base_weights: list[torch.Tensor],
    prompt_pairs: list[tuple[str, str]],
    *,
    all_words: bool = False,
) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
    """Collect per-pair (context [T, D], target values [T, D_out] per layer) on base or LoRA weights."""
    max_len = int(backbone.tokenizer.model_max_length)
    texts_old = [p[0] for p in prompt_pairs]
    texts_new = [p[1] for p in prompt_pairs]
    emb_old = backbone.encode(texts_old, grad=False).tokens.detach()
    emb_new = backbone.encode(texts_new, grad=False).tokens.detach()

    contexts: list[torch.Tensor] = []
    valuess: list[list[torch.Tensor]] = []
    for idx, (old_txt, new_txt) in enumerate(prompt_pairs):
        if all_words:
            c_old = emb_old[idx]
            c_new = emb_new[idx]
        else:
            tok_old = backbone.tokenizer(old_txt, truncation=True, max_length=max_len).input_ids
            tok_new = backbone.tokenizer(new_txt, truncation=True, max_length=max_len).input_ids
            idx_old, idx_new = _extended_aligned_indices(tok_old, tok_new, max_length=max_len)
            c_old = emb_old[idx][idx_old]
            c_new = emb_new[idx][idx_new]

        contexts.append(c_old)
        vals: list[torch.Tensor] = []
        for layer in projection_layers:
            vals.append(layer(c_new).detach())
        valuess.append(vals)
    return contexts, valuess


@torch.no_grad()
def mace_cfr_solve(
    projection_layers: list[nn.Module],
    base_weights: list[torch.Tensor],
    *,
    contexts_list: list[list[torch.Tensor]],
    valuess_list: list[list[list[torch.Tensor]]],
    lamb: float = 0.5,
    preserve_scale: float = 1.0,
    preserve_contexts: list[torch.Tensor] | None = None,
    prior_cache: dict[str, torch.Tensor] | None = None,
    domain_cache: dict[str, torch.Tensor] | None = None,
    preserve_weight: float = 1.0,
    solve_dtype: torch.dtype = torch.float64,
) -> None:
    """Closed-form float64 normal-equation solve in-place on projection_layers."""
    for layer_idx, (layer, w0) in enumerate(zip(projection_layers, base_weights)):
        w0_f = w0.detach().to(device=w0.device, dtype=solve_dtype)
        d_out, d_in = w0_f.shape
        eye = torch.eye(d_in, device=w0.device, dtype=solve_dtype)

        m1 = float(lamb) * w0_f
        m2 = float(lamb) * eye

        for ctxs, valss in zip(contexts_list, valuess_list):
            for c, v_layers in zip(ctxs, valss):
                c_f = c.to(device=w0.device, dtype=solve_dtype)
                v_f = v_layers[layer_idx].to(device=w0.device, dtype=solve_dtype)
                m1 = m1 + (v_f.T @ c_f)
                m2 = m2 + (c_f.T @ c_f)

        if preserve_contexts:
            pres_m1 = torch.zeros_like(m1)
            pres_m2 = torch.zeros_like(m2)
            for c_p in preserve_contexts:
                c_pf = c_p.to(device=w0.device, dtype=solve_dtype)
                v_pf = c_pf @ w0_f.T
                pres_m1 = pres_m1 + (v_pf.T @ c_pf)
                pres_m2 = pres_m2 + (c_pf.T @ c_pf)
            m1 = m1 + float(preserve_scale) * pres_m1
            m2 = m2 + float(preserve_scale) * pres_m2

        if prior_cache is not None and f"{layer_idx}_for_mat1" in prior_cache:
            c1 = prior_cache[f"{layer_idx}_for_mat1"].to(device=w0.device, dtype=solve_dtype)
            c2 = prior_cache[f"{layer_idx}_for_mat2"].to(device=w0.device, dtype=solve_dtype)
            m1 = m1 + float(preserve_scale) * c1
            m2 = m2 + float(preserve_scale) * c2

        if domain_cache is not None and f"{layer_idx}_for_mat1" in domain_cache:
            d1 = domain_cache[f"{layer_idx}_for_mat1"].to(device=w0.device, dtype=solve_dtype)
            d2 = domain_cache[f"{layer_idx}_for_mat2"].to(device=w0.device, dtype=solve_dtype)
            m1 = m1 + float(preserve_scale) * float(preserve_weight) * d1
            m2 = m2 + float(preserve_scale) * float(preserve_weight) * d2

        try:
            w_new = torch.linalg.solve(m2.T, m1.T).T
        except RuntimeError:
            w_new = torch.linalg.solve((m2 + 1e-8 * eye).T, m1.T).T

        layer.weight.data.copy_(w_new.to(dtype=layer.weight.dtype, device=layer.weight.device))


def _importance_sampling_probs(num_train_timesteps: int, temp: float) -> torch.Tensor:
    ts = torch.arange(num_train_timesteps, dtype=torch.float64)
    c1 = 0.2 * float(num_train_timesteps)
    c2 = 0.4 * float(num_train_timesteps)
    raw = torch.sigmoid(float(temp) * (ts - c1)) - torch.sigmoid(float(temp) * (ts - c2))
    raw = raw.clamp_min(1e-8)
    return (raw / raw.sum()).to(dtype=torch.float32)


def build_concept_token_mask(
    tokenizer: Any,
    prompts: list[str],
    concept: str,
    *,
    include_eot: bool = True,
) -> torch.Tensor:
    """Return boolean [B, max_len] mask selecting concept token positions (and optional EOT)."""
    max_len = int(tokenizer.model_max_length)
    tok = tokenizer(
        prompts, padding="max_length", max_length=max_len, truncation=True, return_tensors="pt"
    )
    input_ids = tok.input_ids
    attn_mask = tok.attention_mask
    concept_ids = tokenizer(concept, add_special_tokens=False).input_ids
    eos_id = tokenizer.eos_token_id
    bos_id = tokenizer.bos_token_id

    masks = torch.zeros_like(input_ids, dtype=torch.bool)
    for b in range(input_ids.shape[0]):
        row = input_ids[b].tolist()
        if concept_ids:
            m = len(concept_ids)
            for i in range(len(row) - m + 1):
                if row[i : i + m] == concept_ids:
                    masks[b, i : i + m] = True
        if not masks[b].any():
            for i, tid in enumerate(row):
                if attn_mask[b, i] == 1 and tid != bos_id and tid != eos_id:
                    masks[b, i] = True
        if include_eot and eos_id is not None:
            for i, tid in enumerate(row):
                if tid == eos_id:
                    masks[b, i] = True
                    break
        if not masks[b].any():
            masks[b, 0] = True
    return masks


def mace_attention_loss(
    attn_maps: dict[str, torch.Tensor], concept_masks: torch.Tensor
) -> torch.Tensor:
    """Sum Frobenius norms of cross-attention probabilities over target concept token columns."""
    loss = torch.zeros((), device=concept_masks.device, dtype=torch.float32)
    for probs in attn_maps.values():
        probs_f = probs.float()
        bs = probs_f.shape[0]
        if bs == 1:
            selected = probs_f[0, :, :, concept_masks[0]]
            loss = loss + torch.linalg.norm(selected)
        else:
            for b in range(bs):
                selected = probs_f[b, :, :, concept_masks[b]]
                loss = loss + torch.linalg.norm(selected)
    return loss


def run(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run 3-stage MACE concept erasure on SDUNetBackbone."""
    for mod in backbone.text_encoders():
        mod.eval()
        mod.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)
    backbone.unet.requires_grad_(False)

    before_cpu = snapshot_parameters_cpu(backbone)
    text_kv_keys = list(backbone.parameters("text_kv").keys())

    prior_cache = (
        torch.load(hp.prior_cache_path, map_location="cpu", weights_only=True)
        if hp.prior_cache_path is not None
        else None
    )
    domain_cache = (
        torch.load(hp.domain_cache_path, map_location="cpu", weights_only=True)
        if hp.domain_cache_path is not None
        else None
    )

    projection_layers = mace_projection_layers(backbone, with_to_k=hp.with_to_k)
    base_weights = [layer.weight.detach().clone() for layer in projection_layers]

    anchors = _resolve_anchors(spec)
    concept_pairs_list = [
        _expand_prompt_pairs(
            c_erase,
            c_anchor,
            augment=hp.augment_prompts,
            concept_type=hp.concept_type,
            num_prompts=hp.num_aug_prompts,
        )
        for c_erase, c_anchor in zip(spec.erase, anchors)
    ]

    preserve_contexts: list[torch.Tensor] | None = None
    if spec.preserve:
        pres_tok = backbone.encode(list(spec.preserve), grad=False).tokens.detach()
        preserve_contexts = [pres_tok[i] for i in range(pres_tok.shape[0])]

    # Stage 1: Closed-form refinement
    s1_contexts: list[list[torch.Tensor]] = []
    s1_valuess: list[list[list[torch.Tensor]]] = []
    for pairs in concept_pairs_list:
        c_list, v_list = prepare_cfr_pairs(
            backbone, projection_layers, base_weights, pairs, all_words=hp.all_words
        )
        s1_contexts.append(c_list)
        s1_valuess.append(v_list)

    mace_cfr_solve(
        projection_layers,
        base_weights,
        contexts_list=s1_contexts,
        valuess_list=s1_valuess,
        lamb=hp.lamb,
        preserve_scale=hp.train_preserve_scale,
        preserve_contexts=preserve_contexts,
        prior_cache=prior_cache,
        domain_cache=domain_cache,
        preserve_weight=hp.preserve_weight,
    )
    logger.info("Stage 1 CFR complete across %d concepts (%d layers)", len(spec.erase), len(projection_layers))

    stage1_weights = [layer.weight.detach().clone() for layer in projection_layers]
    stage2_losses: list[float] = []

    if hp.lora_steps > 0:
        num_train_ts = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
        sampling_probs = (
            _importance_sampling_probs(num_train_ts, hp.importance_temp)
            if hp.importance_sampling
            else None
        )
        in_c = int(backbone.unet.config.in_channels)
        sp = int(backbone.unet.config.sample_size)
        gen = torch.Generator("cpu").manual_seed(spec.seed)

        fused_contexts: list[list[torch.Tensor]] = []
        fused_valuess: list[list[list[torch.Tensor]]] = []

        for c_idx, (concept, pairs) in enumerate(zip(spec.erase, concept_pairs_list)):
            with torch.no_grad():
                for layer, w_s1 in zip(projection_layers, stage1_weights):
                    layer.weight.data.copy_(w_s1)

            wrappers = install_kv_lora_wrappers(
                backbone.unet,
                rank=hp.lora_rank,
                alpha=None,
                include_to_k=hp.with_to_k,
                include_to_v=True,
            )
            lora_params = [
                p
                for wrapper in wrappers.values()
                for p in (wrapper.down.weight, wrapper.up.weight)
            ]
            optimizer = torch.optim.AdamW(lora_params, lr=hp.lr, weight_decay=hp.weight_decay)

            prompt_texts = [p[0] for p in pairs]
            prompt_conds = backbone.encode(prompt_texts, grad=False)
            concept_masks = build_concept_token_mask(
                backbone.tokenizer,
                prompt_texts,
                concept,
                include_eot=hp.include_eot_in_concept_mask,
            ).to(backbone.device)

            backbone.unet.train()
            for step_idx in range(hp.lora_steps):
                idx_list = [
                    int(torch.randint(0, len(prompt_texts), (1,), generator=gen).item())
                    for _ in range(hp.batch_size)
                ]
                cond_batch = TextCond(
                    tokens=prompt_conds.tokens[idx_list],
                    pooled=(prompt_conds.pooled[idx_list] if prompt_conds.pooled is not None else None),
                    mask=prompt_conds.mask[idx_list],
                    eot_index=prompt_conds.eot_index[idx_list],
                )
                mask_batch = concept_masks[idx_list]

                noise = torch.randn(
                    (hp.batch_size, in_c, sp, sp), generator=gen, dtype=backbone.dtype
                ).to(backbone.device)
                if sampling_probs is not None:
                    ts = torch.multinomial(
                        sampling_probs, hp.batch_size, replacement=True, generator=gen
                    ).to(device=backbone.device, dtype=torch.long)
                else:
                    ts = torch.randint(
                        0, num_train_ts, (hp.batch_size,), generator=gen
                    ).to(device=backbone.device, dtype=torch.long)

                noisy = backbone.add_noise(torch.zeros_like(noise), noise, ts)
                with capture_differentiable_attention(backbone.unet, cross_only=True) as attn_maps:
                    _ = backbone.predict(noisy, ts, cond_batch)
                    loss = mace_attention_loss(attn_maps, mask_batch)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if hp.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, hp.max_grad_norm)
                optimizer.step()
                stage2_losses.append(float(loss.detach().item()))

            backbone.unet.eval()
            wrapped_proj = mace_projection_layers(backbone, with_to_k=hp.with_to_k)
            lora_ctxs, lora_vals_self = prepare_cfr_pairs(
                backbone, wrapped_proj, stage1_weights, [(p[0], p[0]) for p in pairs], all_words=True
            )
            fused_contexts.append(lora_ctxs)
            fused_valuess.append(lora_vals_self)
            remove_kv_lora_wrappers(backbone.unet, wrappers, merge=False)
            logger.info(
                "Stage 2 concept %d/%d (%r) LoRA done | last_loss=%.4f",
                c_idx + 1,
                len(spec.erase),
                concept,
                stage2_losses[-1],
            )

        # Stage 3: Closed-form fusion of all concept LoRAs back onto Stage-1 weights
        with torch.no_grad():
            for layer, w_s1 in zip(projection_layers, stage1_weights):
                layer.weight.data.copy_(w_s1)

        mace_cfr_solve(
            projection_layers,
            stage1_weights,
            contexts_list=fused_contexts,
            valuess_list=fused_valuess,
            lamb=hp.lamb,
            preserve_scale=hp.fuse_preserve_scale,
            preserve_contexts=preserve_contexts,
            prior_cache=prior_cache,
            domain_cache=domain_cache,
            preserve_weight=hp.preserve_weight,
        )
        logger.info("Stage 3 multi-LoRA closed-form fusion complete")

    edit_stats = summarize_parameter_edits(before_cpu, backbone, text_kv_keys)
    backbone.unet.eval()
    return {
        "edited": text_kv_keys,
        "metrics": {
            "n_concepts": len(spec.erase),
            "stage2_steps_total": len(stage2_losses),
            "stage2_loss_initial": stage2_losses[0] if stage2_losses else 0.0,
            "stage2_loss_final": stage2_losses[-1] if stage2_losses else 0.0,
            **edit_stats,
        },
    }
