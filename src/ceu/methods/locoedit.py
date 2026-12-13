# MIT License — Copyright (c) 2026 CEUniverse authors
"""LocoEdit / LocoGen (Mechanistic Knowledge Localization in Text-to-Image Models).

Clean-room reimplementation of LocoEdit (Basu et al., ICML 2024; upstream
``erase-eval/train_methods/train_locogen.py``) onto ``SDUNetBackbone`` using
``float64`` ``torch.linalg.solve`` over localized ``attn2.{to_k, to_v}`` layers.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone, TextCond
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching LocoEdit (``train_locogen.py``)."""

    concept_type: Literal["object", "style"] = "object"
    start_loc: int = Field(default=7, ge=0)
    seq: int = Field(default=4, ge=1)
    reg_key: float = Field(default=1.0, gt=0.0)
    use_eos: bool = False


def find_locoedit_layers(unet: nn.Module, start_loc: int = 7, seq: int = 4) -> list[str]:
    """Select localized contiguous window of sorted ``attn2.{to_k, to_v}`` Linear layers."""
    all_kv = sorted(
        name
        for name, mod in unet.named_modules()
        if isinstance(mod, nn.Linear) and ("attn2" in name) and ("to_k" in name or "to_v" in name)
    )
    if not all_kv:
        raise RuntimeError("No attn2 to_k/to_v Linear layers found for LocoEdit.")
    raw_start = int(start_loc) * 2
    eff_start = raw_start if raw_start < len(all_kv) else max(0, len(all_kv) - int(seq))
    return all_kv[eff_start : eff_start + int(seq)]


def build_locoedit_prompts(concepts: list[str], concept_type: Literal["object", "style"]) -> list[str]:
    templates = (
        ["{}", "a painting in the style of {}", "a photo in the style of {}", "a picture in the style of {}"]
        if concept_type == "style"
        else ["{}", "an image of {}", "a photo of {}", "a picture of {}"]
    )
    out: list[str] = []
    for c in concepts:
        for tpl in templates:
            out.append(tpl.format(c))
    return out


def extract_subject_token_embeddings(backbone: Backbone, prompts: list[str], *, use_eos: bool = False) -> torch.Tensor:
    """Extract last-subject-token (or EOS) embeddings ``[N, D]`` in ``float64``."""
    tc: TextCond = backbone.encode(prompts, grad=False)
    vecs: list[torch.Tensor] = []
    for i in range(tc.tokens.shape[0]):
        eot = int(tc.eot_index[i].item()) if tc.eot_index is not None else tc.tokens.shape[1] - 1
        pos = eot if use_eos else max(0, eot - 1)
        vecs.append(tc.tokens[i, pos, :].detach().to(torch.float64))
    return torch.stack(vecs, dim=0)


def locoedit_solve_weight(
    weight: torch.Tensor,
    key_embs: torch.Tensor,
    value_embs: torch.Tensor,
    *,
    reg_key: float = 1.0,
) -> torch.Tensor:
    """Solve ``(K^T K + reg I) W'^T = K^T V W^T + reg W^T`` in ``float64``."""
    w64 = weight.detach().to(torch.float64)
    k64 = key_embs.to(device=w64.device, dtype=torch.float64)
    v64 = value_embs.to(device=w64.device, dtype=torch.float64)
    in_dim = w64.shape[1]
    eye = torch.eye(in_dim, device=w64.device, dtype=torch.float64)
    lhs = k64.T @ k64 + float(reg_key) * eye
    rhs = k64.T @ (v64 @ w64.T) + float(reg_key) * w64.T
    solved_t = torch.linalg.solve(lhs, rhs)
    return solved_t.T


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute closed-form localized cross-attention editing."""
    if not spec.erase:
        raise ValueError("LocoEdit requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    layer_names = find_locoedit_layers(backbone.unet, start_loc=hp.start_loc, seq=hp.seq)
    mod_map = dict(backbone.unet.named_modules())

    key_prompts = build_locoedit_prompts(list(spec.erase), hp.concept_type)
    default_anchor = "a painting" if hp.concept_type == "style" else "a photo"
    if isinstance(spec.anchor, str) and spec.anchor.strip():
        anchor_text = spec.anchor.strip()
    elif isinstance(spec.anchor, list) and spec.anchor and spec.anchor[0].strip():
        anchor_text = spec.anchor[0].strip()
    else:
        anchor_text = default_anchor
    val_prompts = [anchor_text] * len(key_prompts)

    with torch.no_grad():
        k64 = extract_subject_token_embeddings(backbone, key_prompts, use_eos=hp.use_eos)
        v64 = extract_subject_token_embeddings(backbone, val_prompts, use_eos=False)

        edited_keys: list[str] = []
        for lname in layer_names:
            proj = mod_map[lname]
            assert isinstance(proj, nn.Linear)
            w_new64 = locoedit_solve_weight(proj.weight, k64, v64, reg_key=hp.reg_key)
            proj.weight.copy_(w_new64.to(proj.weight.dtype).contiguous())
            edited_keys.append(f"unet.{lname}.weight")

    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, edited_keys)
    wall_s = time.perf_counter() - t0
    logger.info(
        "LocoEdit done | concepts=%s layers=%d reg_key=%.2f",
        spec.erase,
        len(edited_keys),
        hp.reg_key,
    )

    return {
        "edited": edited_keys,
        "metrics": {
            "n_edited_tensors": len(edited_keys),
            "n_prompt_pairs": len(key_prompts),
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
