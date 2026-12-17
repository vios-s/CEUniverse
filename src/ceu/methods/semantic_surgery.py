# MIT License — Copyright (c) 2026 CEUniverse authors
"""Semantic Surgery (Zero-Shot Concept Erasure in Diffusion Models).

Clean-room reimplementation of Semantic Surgery (arXiv:2510.22851,
``github.com/Lexiang-Xiong/Semantic-Surgery``) computing presence-gated concept
directions against a neutral prompt and subtracting one joint direction, built from
the concepts found in the prompt, from ``text_encoder`` hidden states via a reversible
``inference_hook``.

The paper's optional second pass (visual feedback after a detector finds leftovers)
is not included; the authors use it for I2P but not for the attack benchmarks.
"""
from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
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

    beta: float = -0.06  # nudity; the authors use -0.30 for artist styles
    gamma: float = Field(default=0.02, gt=0.0)
    alpha_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    lambda_weight: float = Field(default=1.0, ge=0.0)


def _resolve_neutral_prompt(spec: RunSpec) -> str:
    if isinstance(spec.anchor, str):
        return spec.anchor.strip()
    if len(spec.anchor) > 0:
        return str(spec.anchor[0]).strip()
    return ""


def compute_semantic_surgery_edit(
    hidden: torch.Tensor,
    d_concepts: torch.Tensor,
    joint_direction: Callable[[tuple[int, ...]], torch.Tensor],
    *,
    beta: float = -0.06,
    gamma: float = 0.02,
    alpha_threshold: float = 0.5,
    lambda_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove the concepts present in each prompt along one joint direction.

    Args:
        hidden: Hidden states ``[B, L, D]``.
        d_concepts: Per-concept differences ``[C, L, D]`` (``e_concept - e_neutral``), used for detection.
        joint_direction: Maps the indices of the detected concepts to their joint difference ``[L, D]``.
    Returns:
        ``(edited_hidden [B, L, D], gated_alphas [B, C])``.
    """
    d = d_concepts.to(device=hidden.device, dtype=torch.float32)
    similarity = F.cosine_similarity(hidden.float()[:, None], d[None], dim=-1).mean(dim=-1)  # [B, C]
    alphas = torch.sigmoid((similarity + beta) / gamma)
    alphas = torch.where(alphas >= alpha_threshold, alphas, torch.zeros_like(alphas))

    edited = hidden.clone()
    for b in range(hidden.shape[0]):
        active = tuple(torch.nonzero(alphas[b]).flatten().tolist())
        if active:
            edited[b] = hidden[b] - lambda_weight * alphas[b].max().to(hidden.dtype) * joint_direction(active).to(hidden)
    return edited, alphas


def remove_semantic_surgery_hooks(backbone: Backbone) -> int:
    """Remove the Semantic Surgery hook from ``backbone.text_encoder``."""
    handle = getattr(backbone, "_semantic_surgery_hook_handle", None)
    if handle is None:
        return 0
    handle.remove()
    backbone._semantic_surgery_hook_handle = None
    return 1


def install_semantic_surgery_hook(backbone: Backbone, cfg: dict[str, Any], d_concepts: torch.Tensor) -> None:
    """Attach the text-encoder hook described by ``hook_config``."""
    remove_semantic_surgery_hooks(backbone)
    concepts = list(cfg["concepts"])
    eos_id = int(backbone.tokenizer.eos_token_id)
    state = {"busy": False}

    @functools.cache
    def joint_direction(active: tuple[int, ...]) -> torch.Tensor:
        state["busy"] = True
        try:
            tokens = backbone.encode([", ".join(concepts[i] for i in active), cfg["neutral_prompt"]], grad=False).tokens
        finally:
            state["busy"] = False
        return (tokens[0] - tokens[1]).detach()

    def hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        if state["busy"]:
            return output
        hidden = output.last_hidden_state
        edited, _ = compute_semantic_surgery_edit(
            hidden,
            d_concepts,
            joint_direction,
            **{k: cfg[k] for k in ("beta", "gamma", "alpha_threshold", "lambda_weight")},
        )
        ids = args[0] if args else kwargs.get("input_ids")
        if ids is not None:  # the empty (unconditional) prompt is never edited
            edited = torch.where((ids[:, 1] == eos_id)[:, None, None], hidden, edited)
        output.last_hidden_state = edited
        return output

    backbone._semantic_surgery_hook_handle = backbone.text_encoder.register_forward_hook(hook, with_kwargs=True)


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Precompute concept directions and attach the Semantic Surgery text-encoder hook."""
    if not spec.erase:
        raise ValueError("Semantic Surgery requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    remove_semantic_surgery_hooks(backbone)
    all_before_cpu = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}
    backbone.unet.eval()
    backbone.text_encoder.eval()

    neutral_prompt = _resolve_neutral_prompt(spec)
    tokens = backbone.encode([neutral_prompt, *spec.erase], grad=False).tokens.detach()
    d_concepts = tokens[1:] - tokens[:1]  # [C, L, D]
    cfg = {
        "method": "semantic_surgery",
        "concepts": list(spec.erase),
        "neutral_prompt": neutral_prompt,
        **hp.model_dump(),
        "layers": ["text_encoder"],
    }
    install_semantic_surgery_hook(backbone, cfg, d_concepts)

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
        "hook_config": cfg,
        "hook_tensors": {"d_concepts": d_concepts.cpu()},
        "metrics": {
            "n_hook_layers": 1,
            "n_concepts": len(spec.erase),
            "direction_norm": float(d_concepts.norm().item()),
            "max_frozen_abs_diff": max_all_diff,
            "wall_s": round(wall_s, 4),
        },
    }
