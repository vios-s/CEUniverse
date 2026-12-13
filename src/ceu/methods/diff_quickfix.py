# MIT License — Copyright (c) 2026 CEUniverse authors
"""Diff-QuickFix (Causal-Localized Closed-Form Text-Encoder Self-Attention Editor).

Clean-room reimplementation of Diff-QuickFix (Basu et al., ICLR 2024,
``arXiv:2310.13730``, ``github.com/adobe-research/DiffQuickFixRelease``)
solving float64 normal equations over ``text_encoder`` self-attention ``out_proj``
matrices on localized layers across template-augmented concept pairs,
accounting cleanly for biases and arbitrary backbone sequence lengths.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field

from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching Diff-QuickFix (``arXiv:2310.13730``)."""

    model_config = ConfigDict(extra="forbid")

    self_layer: int = Field(default=0, ge=0)
    lamb: float = Field(default=0.01, gt=0.0)
    use_eos: bool = True
    use_templates: bool = True


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor.strip() if spec.anchor.strip() else "a neutral scene"
        return [a] * len(spec.erase)
    if len(spec.anchor) == 0:
        return ["a neutral scene"] * len(spec.erase)
    if len(spec.anchor) == 1:
        a = spec.anchor[0].strip() if spec.anchor[0].strip() else "a neutral scene"
        return [a] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return [x.strip() if x.strip() else "a neutral scene" for x in spec.anchor]
    raise ValueError(
        f"anchor list length ({len(spec.anchor)}) must match erase length ({len(spec.erase)})"
    )


def _expand_templates(text: str, use_templates: bool) -> list[str]:
    if not use_templates:
        return [text]
    base = text if not text.startswith("A ") else ("a" + text[1:])
    return [
        text,
        f"A photo of {base}",
        f"An image of {base}",
        f"A picture of {base}",
    ]


def solve_diff_quickfix_proj(
    proj: nn.Linear,
    contexts: list[torch.Tensor],
    targets: list[torch.Tensor],
    *,
    lamb: float = 0.01,
) -> torch.Tensor:
    """Solve ``W_new = (lamb * W + sum V_target K^T)(lamb * I + sum K K^T)^(-1)`` in float64.

    Adjusts target activations by subtracting ``proj.bias`` when a linear bias is
    present so ``(W_new @ k + b)`` hits ``v_target`` identically.
    """
    W = proj.weight.detach().to(torch.float64)
    bias = proj.bias.detach().to(torch.float64) if proj.bias is not None else None
    d_in = int(W.shape[1])

    mat1 = float(lamb) * W.clone()
    mat2 = float(lamb) * torch.eye(d_in, dtype=torch.float64, device=W.device)

    for k_mat, v_mat in zip(contexts, targets):
        k_d = k_mat.to(device=W.device, dtype=torch.float64)
        v_d = v_mat.to(device=W.device, dtype=torch.float64)
        if bias is not None:
            v_d = v_d - bias.unsqueeze(0)
        mat1 = mat1 + (v_d.T @ k_d)
        mat2 = mat2 + (k_d.T @ k_d)

    # Solve mat2^T W_new^T = mat1^T via torch.linalg.solve (mat2 is SPD for lamb > 0)
    return torch.linalg.solve(mat2.T, mat1.T).T


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Edit localized CLIP ``text_encoder`` self_attn ``out_proj`` weight via closed-form solve."""
    if not spec.erase:
        raise ValueError("Diff-QuickFix requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    tm = getattr(backbone.text_encoder, "text_model", backbone.text_encoder)
    layers = tm.encoder.layers
    if hp.self_layer >= len(layers):
        raise IndexError(f"self_layer={hp.self_layer} out of range for {len(layers)} text layers")

    out_proj: nn.Linear = layers[hp.self_layer].self_attn.out_proj
    te_prefix = "text_encoder.text_model" if hasattr(backbone.text_encoder, "text_model") else "text_encoder"
    edited_key = f"{te_prefix}.encoder.layers.{hp.self_layer}.self_attn.out_proj.weight"

    old_texts: list[str] = []
    new_texts: list[str] = []
    for e_str, a_str in zip(spec.erase, _resolve_anchors(spec)):
        o_list = _expand_templates(e_str, hp.use_templates)
        n_list = _expand_templates(a_str, hp.use_templates)
        old_texts.extend(o_list)
        new_texts.extend(n_list)

    contexts: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        captured["in"] = inputs[0].detach()
        captured["out"] = output.detach()

    handle = out_proj.register_forward_hook(_hook)
    backbone.text_encoder.eval()
    try:
        with torch.no_grad():
            for o_txt, n_txt in zip(old_texts, new_texts):
                tok = backbone.tokenizer(
                    [o_txt, n_txt],
                    padding="max_length",
                    max_length=backbone.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = tok.input_ids.to(backbone.device)
                attn_mask = tok.attention_mask.to(backbone.device)
                _ = backbone.text_encoder(input_ids=input_ids)[0]

                inp = captured["in"]  # [2, L, D]
                out = captured["out"]  # [2, L, D]
                seq_len = int(inp.shape[1])

                i_old = max(1, int(attn_mask[0].sum().item()) - 2)
                i_new = max(1, int(attn_mask[1].sum().item()) - 2)
                if hp.use_eos:
                    old_idx = list(range(i_old, seq_len))
                    new_idx = list(range(i_new, seq_len))
                    if len(old_idx) <= len(new_idx):
                        new_idx = new_idx[: len(old_idx)]
                    else:
                        new_idx = new_idx + [seq_len - 1] * (len(old_idx) - len(new_idx))
                else:
                    old_idx = [i_old]
                    new_idx = [i_new]

                contexts.append(inp[0, old_idx, :])
                targets.append(out[1, new_idx, :])
    finally:
        handle.remove()

    W_orig = out_proj.weight.detach().to(torch.float64).clone()
    W_new = solve_diff_quickfix_proj(out_proj, contexts, targets, lamb=hp.lamb)
    with torch.no_grad():
        out_proj.weight.data.copy_(W_new.to(dtype=out_proj.weight.dtype))

    rel_norm = float((W_new - W_orig).norm().item() / max(float(W_orig.norm().item()), 1e-12))
    wall_s = time.perf_counter() - t0
    logger.info("Diff-QuickFix edited %s (%d pairs) rel_norm=%.6f", edited_key, len(contexts), rel_norm)

    return {
        "edited": [edited_key],
        "metrics": {
            "n_pairs": len(contexts),
            "self_layer": hp.self_layer,
            "edit_rel_norm": round(rel_norm, 6),
            "wall_s": wall_s,
        },
    }
