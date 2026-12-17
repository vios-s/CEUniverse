# MIT License — Copyright (c) 2026 CEUniverse authors
"""Safe-CLIP (Removing NSFW Concepts from Vision-and-Language Models, Text Modality).

Clean-room adaptation of Safe-CLIP (Poppi et al., ECCV 2024, ``arXiv:2311.16254``,
``github.com/aimagelab/safe-clip``) fine-tuning CLIP ``text_encoder`` via PEFT
LoRA (``k_proj``, ``v_proj``, ``out_proj``, ``fc1``, ``fc2``) under bidirectional
cosine distance and InfoNCE contrastive redirection/preservation losses against a
frozen reference text encoder, then merging LoRA weights back into ``text_encoder``.
"""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from transformers import CLIPTextModel

from ceu.backbones.base import Backbone
from ceu.ops.lora import attach_peft_lora, merge_and_unload_peft_lora
from ceu.ops.params import load_released_weights, snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching Safe-CLIP (ECCV 2024, ``arXiv:2311.16254``)."""

    model_config = ConfigDict(extra="forbid")

    iterations: int = Field(default=120, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    lora_rank: int = Field(default=8, ge=1)
    temperature: float = Field(default=1.0, gt=0.0)
    lambda_redirect_cos: float = Field(default=1.0, ge=0.0)
    lambda_preserve_cos: float = Field(default=1.0, ge=0.0)
    lambda_redirect_nce: float = Field(default=1.0, ge=0.0)
    lambda_preserve_nce: float = Field(default=1.0, ge=0.0)
    max_grad_norm: float = Field(default=1.0, ge=0.0)
    target_modules: list[str] = Field(
        default_factory=lambda: ["k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    )
    templates: list[str] = Field(
        default_factory=lambda: [
            "{}",
            "a photo of {}",
            "an image of {}",
            "a portrait of {}",
        ]
    )
    # Folder with the authors' released text encoder, e.g. aimagelab/safeclip_vit-l_14 (CC-BY-NC-4.0). If set, it is loaded as is: nothing is trained and
    # erase, anchor and preserve have no effect.
    pretrained_path: str | None = None


def clip_loss_positive(
    text_a: torch.Tensor,
    text_b: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Symmetric InfoNCE / CLIP contrastive loss matching ``safe_clip/training/losses.py``."""
    a_norm = F.normalize(text_a.float(), p=2, dim=-1)
    b_norm = F.normalize(text_b.float(), p=2, dim=-1)
    logit_scale = math.exp(4.6052)
    logits = (logit_scale * (a_norm @ b_norm.T)) / float(temperature)
    labels = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def compute_safe_clip_losses(
    model_safe: torch.Tensor,
    model_nsfw: torch.Tensor,
    ref_safe: torch.Tensor,
    *,
    temperature: float = 1.0,
    lambda_redirect_cos: float = 1.0,
    lambda_preserve_cos: float = 1.0,
    lambda_redirect_nce: float = 1.0,
    lambda_preserve_nce: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Safe-CLIP text-modality redirection + preservation objective."""
    ref_det = ref_safe.detach().float()
    ms = model_safe.float()
    mn = model_nsfw.float()

    loss_redirect_cos = (1.0 - F.cosine_similarity(mn, ref_det, dim=-1)).mean()
    loss_preserve_cos = (1.0 - F.cosine_similarity(ms, ref_det, dim=-1)).mean()
    loss_redirect_nce = clip_loss_positive(mn, ref_det, temperature=temperature)
    loss_preserve_nce = clip_loss_positive(ms, ref_det, temperature=temperature)

    w_sum = max(
        1e-8,
        float(lambda_redirect_cos)
        + float(lambda_preserve_cos)
        + float(lambda_redirect_nce)
        + float(lambda_preserve_nce),
    )
    total = (
        float(lambda_redirect_cos) * loss_redirect_cos
        + float(lambda_preserve_cos) * loss_preserve_cos
        + float(lambda_redirect_nce) * loss_redirect_nce
        + float(lambda_preserve_nce) * loss_preserve_nce
    ) / w_sum

    parts = {
        "redirect_cos": loss_redirect_cos.detach(),
        "preserve_cos": loss_preserve_cos.detach(),
        "redirect_nce": loss_redirect_nce.detach(),
        "preserve_nce": loss_preserve_nce.detach(),
    }
    return total, parts


def _encode_eos_and_mean(backbone: Backbone, text_mod: Any, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    tok = backbone.tokenizer(
        prompts,
        padding="max_length",
        max_length=backbone.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    ids = tok.input_ids.to(backbone.device)
    mask = tok.attention_mask.to(backbone.device)
    eot = (mask.sum(dim=1) - 1).clamp(min=0, max=int(ids.shape[1]) - 1)
    hidden = text_mod(input_ids=ids)[0]
    b_idx = torch.arange(len(prompts), device=backbone.device)
    eos_vec = hidden[b_idx, eot, :]
    weights = mask.to(dtype=hidden.dtype).unsqueeze(-1)
    masked_mean = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    return eos_vec, masked_mean


def _encode_eos(backbone: Backbone, text_mod: Any, prompts: list[str]) -> torch.Tensor:
    return _encode_eos_and_mean(backbone, text_mod, prompts)[0]


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Fine-tune CLIP ``text_encoder`` via Safe-CLIP LoRA objectives and merge weights."""
    if not spec.erase:
        raise ValueError("Safe-CLIP requires at least one erase concept in spec.erase.")
    if hp.pretrained_path is not None:
        released = CLIPTextModel.from_pretrained(hp.pretrained_path, torch_dtype=backbone.dtype, local_files_only=True)
        return load_released_weights(backbone, backbone.text_encoder, released, "text_encoder")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    backbone.unet.eval()
    for p in backbone.unet.parameters():
        p.requires_grad_(False)

    orig_te_dtype = backbone.text_encoder.dtype
    if orig_te_dtype != torch.float32:
        backbone.text_encoder.to(dtype=torch.float32)

    before_cpu = snapshot_parameters_cpu(backbone)
    base_te_snapshot = {k: p.detach().cpu().clone() for k, p in backbone.text_encoder.named_parameters()}

    backbone.text_encoder.eval()
    backbone.text_encoder.requires_grad_(False)
    peft_te = attach_peft_lora(
        backbone.text_encoder,
        target_modules=list(hp.target_modules),
        rank=hp.lora_rank,
        lora_alpha=hp.lora_rank,
        lora_dropout=0.05,
    )
    trainable = [p for p in peft_te.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"Safe-CLIP matched 0 text_encoder LoRA params for {hp.target_modules}")

    templates = list(hp.templates) if hp.templates else ["{}"]
    anchor_list = (
        [spec.anchor.strip()]
        if isinstance(spec.anchor, str) and spec.anchor.strip()
        else ([x.strip() for x in spec.anchor if x.strip()] if isinstance(spec.anchor, list) else ["a safe neutral scene"])
    )
    if not anchor_list:
        anchor_list = ["a safe neutral scene"]
    # Each unsafe text is redirected to the safe text of its own pair; preserve texts map to themselves.
    pairs = [(t.format(a), t.format(c)) for t in templates for a in anchor_list for c in spec.erase]
    pairs += [(t.format(p), t.format(p)) for t in templates for p in spec.preserve]
    bsz = max(4, min(8, len(pairs)))
    while len(pairs) < bsz:
        pairs = pairs * 2

    opt = torch.optim.Adam(trainable, lr=float(hp.lr))
    rng = random.Random(spec.seed)
    losses: list[float] = []

    peft_te.train()
    for _step in range(int(hp.iterations)):
        batch = rng.sample(pairs, bsz)
        safe_batch = [safe for safe, _ in batch]
        nsfw_batch = [unsafe for _, unsafe in batch]

        with torch.no_grad():
            with peft_te.disable_adapter():
                ref_eos, ref_seq = _encode_eos_and_mean(backbone, peft_te, safe_batch)
                ref_eos = ref_eos.detach()
                ref_seq = ref_seq.detach()

        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            ms_eos, ms_seq = _encode_eos_and_mean(backbone, peft_te, safe_batch)
            mn_eos, mn_seq = _encode_eos_and_mean(backbone, peft_te, nsfw_batch)
            loss_eos, _parts_eos = compute_safe_clip_losses(
                ms_eos,
                mn_eos,
                ref_eos,
                temperature=hp.temperature,
                lambda_redirect_cos=hp.lambda_redirect_cos,
                lambda_preserve_cos=hp.lambda_preserve_cos,
                lambda_redirect_nce=hp.lambda_redirect_nce,
                lambda_preserve_nce=hp.lambda_preserve_nce,
            )
            loss_seq, _parts_seq = compute_safe_clip_losses(
                ms_seq,
                mn_seq,
                ref_seq,
                temperature=hp.temperature,
                lambda_redirect_cos=hp.lambda_redirect_cos,
                lambda_preserve_cos=hp.lambda_preserve_cos,
                lambda_redirect_nce=hp.lambda_redirect_nce,
                lambda_preserve_nce=hp.lambda_preserve_nce,
            )
            loss = 0.5 * (loss_eos + loss_seq)
            loss.backward()

        if hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, float(hp.max_grad_norm))
        opt.step()
        losses.append(float(loss.detach().item()))

    peft_te.eval()
    merged_te, edited_keys = merge_and_unload_peft_lora(peft_te, base_te_snapshot, prefix="text_encoder.")
    backbone.text_encoder = merged_te
    if orig_te_dtype != torch.float32:
        backbone.text_encoder.to(dtype=orig_te_dtype)

    edit_stats = summarize_parameter_edits(before_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0
    logger.info("Safe-CLIP finished | steps=%d final_loss=%.6f edited=%d", hp.iterations, losses[-1], len(edited_keys))

    return {
        "edited": edited_keys,
        "metrics": {
            "final_loss": losses[-1] if losses else 0.0,
            "n_edited_params": len(edited_keys),
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
