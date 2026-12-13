# MIT License — Copyright (c) 2026 CEUniverse authors
"""Semantic Surgery (Prompt-Level Concept Erasure via Inference-Time Token Editing).

Clean-room reimplementation of Semantic Surgery (arXiv:2510.22851,
``github.com/NiuYueH/Semantic-Surgery``) computing presence-gated concept
directions against a neutral prompt and subtracting activated directions from
``text_encoder`` hidden states via a reversible ``inference_hook``.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching Semantic Surgery (``arXiv:2510.22851``)."""

    model_config = ConfigDict(extra="forbid")

    beta: float = -0.35
    gamma: float = Field(default=0.05, gt=0.0)
    alpha_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    lambda_weight: float = Field(default=1.0, ge=0.0)
    templates: list[str] = Field(default_factory=lambda: ["{}", "a photo of {}", "an image of {}"])
    remove_existing_hooks: bool = True


def _resolve_neutral_prompt(spec: RunSpec) -> str:
    if isinstance(spec.anchor, str):
        return spec.anchor.strip()
    if len(spec.anchor) > 0:
        return str(spec.anchor[0]).strip()
    return ""


def _resolve_eos_indices(input_ids: torch.Tensor | None, seq_len: int, eos_token_id: int | None) -> torch.Tensor | None:
    if input_ids is None:
        return None
    if eos_token_id is not None:
        matches = input_ids == int(eos_token_id)
        if matches.any():
            return matches.int().argmax(dim=-1)
    return input_ids.argmax(dim=-1).clamp(0, seq_len - 1)


def compute_semantic_surgery_edit(
    hidden: torch.Tensor,
    d_concepts: torch.Tensor,
    u_concepts: torch.Tensor,
    *,
    eos_indices: torch.Tensor | None = None,
    beta: float = -0.35,
    gamma: float = 0.05,
    alpha_threshold: float = 0.3,
    lambda_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute gated Semantic Surgery token adjustment.

    Args:
        hidden: Hidden states ``[B, L, D]``.
        d_concepts: Difference tensors ``[C, L, D]`` (``e_erase - e_neutral``).
        u_concepts: Unit EOS direction vectors ``[C, D]``.
    Returns:
        ``(edited_hidden [B, L, D], gated_alphas [B, C])``.
    """
    bsz, seq_len, _dim = hidden.shape
    if eos_indices is not None:
        batch_idx = torch.arange(bsz, device=hidden.device)
        h_eos = hidden[batch_idx, eos_indices, :]  # [B, D]
    else:
        h_eos = hidden[:, -1, :]  # [B, D]

    h_f = h_eos.float()
    u_f = u_concepts.to(device=hidden.device, dtype=torch.float32)
    h_norm = F.normalize(h_f, p=2, dim=-1)  # [B, D]
    u_norm = F.normalize(u_f, p=2, dim=-1)  # [C, D]
    cos_sim = h_norm @ u_norm.T  # [B, C]

    alphas = torch.sigmoid((cos_sim + float(beta)) / float(gamma))
    alphas = torch.where(alphas >= float(alpha_threshold), alphas, torch.zeros_like(alphas))

    d_c = d_concepts.to(device=hidden.device, dtype=hidden.dtype)  # [C, L, D]
    weights = (float(lambda_weight) * alphas).to(dtype=hidden.dtype)  # [B, C]
    delta = torch.einsum("bc,cld->bld", weights, d_c)
    return hidden - delta, alphas


def remove_semantic_surgery_hooks(backbone: Backbone) -> int:
    """Remove any Semantic Surgery forward hook attached to ``backbone.text_encoder``."""
    removed = 0
    handle = getattr(backbone, "_semantic_surgery_hook_handle", None)
    if handle is not None:
        handle.remove()
        setattr(backbone, "_semantic_surgery_hook_handle", None)
        removed += 1
    te_handle = getattr(backbone.text_encoder, "_ceu_semantic_surgery_hook_handle", None)
    if te_handle is not None and te_handle is not handle:
        te_handle.remove()
        setattr(backbone.text_encoder, "_ceu_semantic_surgery_hook_handle", None)
        removed += 1
    elif te_handle is not None:
        setattr(backbone.text_encoder, "_ceu_semantic_surgery_hook_handle", None)
    return removed


def _make_semantic_surgery_hook(
    d_concepts: torch.Tensor,
    u_concepts: torch.Tensor,
    *,
    eos_token_id: int | None,
    beta: float,
    gamma: float,
    alpha_threshold: float,
    lambda_weight: float,
):
    state = {"in_hook": False}

    def _hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        if state["in_hook"]:
            return output
        hs = output[0] if isinstance(output, (tuple, dict)) or hasattr(output, "last_hidden_state") else output
        input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
        eos_idx = _resolve_eos_indices(input_ids, int(hs.shape[1]), eos_token_id)

        edited, _ = compute_semantic_surgery_edit(
            hs,
            d_concepts,
            u_concepts,
            eos_indices=eos_idx,
            beta=beta,
            gamma=gamma,
            alpha_threshold=alpha_threshold,
            lambda_weight=lambda_weight,
        )
        if isinstance(output, tuple):
            return (edited, *output[1:])
        if hasattr(output, "last_hidden_state") and isinstance(output, dict):
            out_dict = dict(output)
            out_dict["last_hidden_state"] = edited
            return type(output)(**out_dict)
        return edited

    return _hook


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Precompute neutral/concept embeddings and attach Semantic Surgery text-encoder hook."""
    if not spec.erase:
        raise ValueError("Semantic Surgery requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    if hp.remove_existing_hooks:
        remove_semantic_surgery_hooks(backbone)

    all_before_cpu = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}
    backbone.unet.eval()
    backbone.text_encoder.eval()

    neutral_prompt = _resolve_neutral_prompt(spec)
    templates = list(hp.templates) if hp.templates else ["{}"]
    eos_token_id = getattr(backbone.tokenizer, "eos_token_id", None)

    e_neutral_tc = backbone.encode([neutral_prompt], grad=False)
    e_neutral = e_neutral_tc.tokens.detach()  # [1, L, D]
    e_n_eos_idx = int(e_neutral_tc.eot_index[0].item()) if e_neutral_tc.eot_index is not None else -1
    e_neutral_eos = e_neutral[0, e_n_eos_idx, :]  # [D]

    d_list: list[torch.Tensor] = []
    u_list: list[torch.Tensor] = []
    for concept in spec.erase:
        c_prompts = [t.format(concept) for t in templates]
        tc_c = backbone.encode(c_prompts, grad=False)
        mean_tok = tc_c.tokens.detach().mean(dim=0, keepdim=True)  # [1, L, D]
        d_c = (mean_tok - e_neutral).squeeze(0)  # [L, D]

        if tc_c.eot_index is not None:
            idx = torch.arange(len(c_prompts), device=tc_c.tokens.device)
            eos_vecs = tc_c.tokens.detach()[idx, tc_c.eot_index, :]
        else:
            eos_vecs = tc_c.tokens.detach()[:, -1, :]
        u_raw = eos_vecs.mean(dim=0) - e_neutral_eos
        u_c = F.normalize(u_raw.float(), p=2, dim=0)
        d_list.append(d_c)
        u_list.append(u_c)

    d_concepts = torch.stack(d_list, dim=0).detach()  # [C, L, D]
    u_concepts = torch.stack(u_list, dim=0).detach()  # [C, D]

    handle = backbone.text_encoder.register_forward_hook(
        _make_semantic_surgery_hook(
            d_concepts,
            u_concepts,
            eos_token_id=eos_token_id,
            beta=hp.beta,
            gamma=hp.gamma,
            alpha_threshold=hp.alpha_threshold,
            lambda_weight=hp.lambda_weight,
        ),
        with_kwargs=True,
    )
    setattr(backbone, "_semantic_surgery_hook_handle", handle)
    setattr(backbone.text_encoder, "_ceu_semantic_surgery_hook_handle", handle)

    max_all_diff = max(
        (
            float((p.detach().cpu() - all_before_cpu[k]).abs().max().item())
            for k, p in backbone._all_param_map().items()
        ),
        default=0.0,
    )
    wall_s = time.perf_counter() - t0
    logger.info(
        "Semantic Surgery hook installed | n_concepts=%d beta=%.2f gamma=%.3f thresh=%.2f",
        len(spec.erase),
        hp.beta,
        hp.gamma,
        hp.alpha_threshold,
    )

    return {
        "edited": [],
        "hook_config": {
            "method": "semantic_surgery",
            "concepts": list(spec.erase),
            "neutral_prompt": neutral_prompt,
            "beta": float(hp.beta),
            "gamma": float(hp.gamma),
            "alpha_threshold": float(hp.alpha_threshold),
            "lambda_weight": float(hp.lambda_weight),
            "layers": ["text_encoder"],
        },
        "hook_tensors": {
            "d_concepts": d_concepts.cpu(),
            "u_concepts": u_concepts.cpu(),
        },
        "metrics": {
            "n_hook_layers": 1,
            "n_concepts": len(spec.erase),
            "direction_norm": float(d_concepts.norm().item()),
            "max_frozen_abs_diff": max_all_diff,
            "wall_s": round(wall_s, 4),
        },
    }
