# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room implementation of Unified Concept Editing (Gandikota et al., WACV 2024, arXiv:2308.14761).
"""Unified Concept Editing (UCE) closed-form cross-attention K/V editor."""
from __future__ import annotations

import logging
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict

from ceu.ops.closed_form import NormalEquations
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    erase_scale: float = 1.0
    preserve_scale: float = 1.0  # the authors use 0.1 when they preserve a long list of artists
    lamb: float = 0.5
    technique: Literal["replace", "tensor"] = "replace"
    with_to_k: bool = True


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor if spec.anchor != "" else " "
        return [a] * len(spec.erase)
    if len(spec.anchor) != len(spec.erase):
        raise ValueError(
            f"anchor list length ({len(spec.anchor)}) must match erase length ({len(spec.erase)})"
        )
    return [a if a != "" else " " for a in spec.anchor]


@torch.no_grad()
def _prepare_contexts(
    backbone: Any,
    old_texts: list[str],
    new_texts: list[str],
    preserve_texts: list[str],
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor]]:
    unique_texts = list(dict.fromkeys(old_texts + new_texts + preserve_texts))
    cond = backbone.encode(unique_texts, grad=False)
    idx_map = {t: i for i, t in enumerate(unique_texts)}

    if backbone.family == "sdxl_unet":  # one row per prompt, as in the authors' current script
        last = [last_subject_token(cond.tokens[i], cond.mask[i]).to(torch.float64) for i in range(len(unique_texts))]
        return (
            [(last[idx_map[o]], last[idx_map[n]]) for o, n in zip(old_texts, new_texts)],
            [last[idx_map[t]] for t in preserve_texts],
        )

    erase_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for old_t, new_t in zip(old_texts, new_texts):
        io, inew = idx_map[old_t], idx_map[new_t]
        emb_old = cond.tokens[io]
        emb_new = cond.tokens[inew]
        i_old = max(0, int(cond.mask[io].sum().item()) - 2)
        i_new = max(0, int(cond.mask[inew].sum().item()) - 2)
        far = max(i_old, i_new)
        n = len(emb_old)
        old_slice = emb_old[i_old : n - max(0, far - i_old)].to(torch.float64)
        new_slice = emb_new[i_new : n - max(0, far - i_new)].to(torch.float64)
        erase_pairs.append((old_slice, new_slice))

    preserve_ctxs = [cond.tokens[idx_map[t]].to(torch.float64) for t in preserve_texts]
    return erase_pairs, preserve_ctxs


def last_subject_token(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return the ``[1, D]`` embedding just before the end token. An empty prompt gives BOS (CLIP) or the last padding token (T5)."""
    return tokens[int(mask.sum().item()) - 2][None]


@torch.no_grad()
def _run_uce_flux(backbone: Any, spec: RunSpec, hparams: HParams, log: logging.Logger) -> dict[str, Any]:
    """F2 MMDiT closed-form solve on context_embedder (T5) and text_embedder.linear_1 (CLIP pooled)."""
    old_texts = list(spec.erase)
    new_texts = [a.strip() for a in _resolve_anchors(spec)]
    preserve_texts = list(spec.preserve)

    unique_texts = list(dict.fromkeys(old_texts + new_texts + preserve_texts))
    cond = backbone.encode(unique_texts, grad=False)
    idx_map = {t: i for i, t in enumerate(unique_texts)}

    # One row per prompt: the last subject token, as in the authors' uce_flux_edit.py
    last = {t: last_subject_token(cond.tokens[i], cond.mask[i]).to(torch.float64) for t, i in idx_map.items()}
    erase_pairs = [(last[o], last[a]) for o, a in zip(old_texts, new_texts)]
    preserve_ctxs = [last[t] for t in preserve_texts]

    target_specs: list[tuple[str, torch.nn.Linear, list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor]]] = [
        ("transformer.context_embedder.weight", backbone.transformer.context_embedder, erase_pairs, preserve_ctxs)
    ]
    if cond.pooled is not None and hasattr(backbone.transformer, "time_text_embed"):
        lin1 = backbone.transformer.time_text_embed.text_embedder.linear_1
        p_erase = [
            (
                cond.pooled[idx_map[o]].unsqueeze(0).to(torch.float64),
                cond.pooled[idx_map[a]].unsqueeze(0).to(torch.float64),
            )
            for o, a in zip(old_texts, new_texts)
        ]
        p_preserve = [cond.pooled[idx_map[t]].unsqueeze(0).to(torch.float64) for t in preserve_texts]
        target_specs.append(
            ("transformer.time_text_embed.text_embedder.linear_1.weight", lin1, p_erase, p_preserve)
        )

    edited: list[str] = []
    rel_norms: list[float] = []
    for full_key, proj, e_pairs, p_ctxs in target_specs:
        dtype = proj.weight.dtype
        W = proj.weight.detach().to(torch.float64)
        neq = NormalEquations(d_out=W.shape[0], d_in=W.shape[1], device=W.device)
        for ctx, new_emb in e_pairs:
            if hparams.technique == "tensor":
                u = ctx @ W.T
                u = u / u.norm().clamp_min(1e-12)
                v_new = new_emb @ W.T
                val = v_new - (u * v_new).sum() * u
            else:
                val = new_emb @ W.T
            neq.add_erase(ctx, val, scale=hparams.erase_scale)
        for ctx in p_ctxs:
            neq.add_preserve(ctx, W, scale=hparams.preserve_scale)
        W_new = neq.solve(W, lamb=hparams.lamb)
        rel = float((W_new - W).norm().item() / max(W.norm().item(), 1e-12))
        rel_norms.append(rel)
        proj.weight.data.copy_(W_new.to(dtype))
        edited.append(full_key)

    mean_rel = float(sum(rel_norms) / len(rel_norms)) if rel_norms else 0.0
    max_rel = max(rel_norms) if rel_norms else 0.0
    log.info("UCE (flux_mmdit) edited %d tensors; mean_rel=%.6f max_rel=%.6f", len(edited), mean_rel, max_rel)
    return {
        "edited": edited,
        "metrics": {
            "n_erase_pairs": len(erase_pairs),
            "n_preserve": len(preserve_ctxs),
            "n_tensors": len(edited),
            "edit_rel_norm_mean": round(mean_rel, 6),
            "edit_rel_norm_max": round(max_rel, 6),
        },
    }


@torch.no_grad()
def run(backbone: Any, spec: RunSpec, hparams: HParams, log: logging.Logger) -> dict[str, Any]:
    if getattr(backbone, "family", "sd_unet") == "flux_mmdit":
        return _run_uce_flux(backbone, spec, hparams, log)
    old_texts = list(spec.erase)
    new_texts = [a.strip() for a in _resolve_anchors(spec)]
    preserve_texts = list(spec.preserve)

    erase_pairs, preserve_ctxs = _prepare_contexts(backbone, old_texts, new_texts, preserve_texts)

    ca_layers = backbone.cross_attn_layers()
    mats = [layer.to_v for layer in ca_layers] + (
        [layer.to_k for layer in ca_layers] if hparams.with_to_k else []
    )
    id_to_name = {id(mod): name for name, mod in backbone.unet.named_modules()}

    edited: list[str] = []
    rel_norms: list[float] = []
    for proj in mats:
        if proj.bias is not None:
            raise ValueError(f"expected bias-free cross-attn linear, got bias on {id_to_name.get(id(proj))}")
        dtype = proj.weight.dtype
        W = proj.weight.detach().to(torch.float64)
        neq = NormalEquations(d_out=W.shape[0], d_in=W.shape[1], device=W.device)

        for ctx, new_emb in erase_pairs:
            if hparams.technique == "tensor":
                u = ctx @ W.T
                u = u / u.norm()
                v_new = new_emb @ W.T
                val = v_new - (u * v_new).sum() * u
            else:
                val = new_emb @ W.T
            neq.add_erase(ctx, val, scale=hparams.erase_scale)

        for ctx in preserve_ctxs:
            neq.add_preserve(ctx, W, scale=hparams.preserve_scale)

        W_new = neq.solve(W, lamb=hparams.lamb)
        rel = float((W_new - W).norm().item() / max(W.norm().item(), 1e-12))
        rel_norms.append(rel)
        proj.weight.data.copy_(W_new.to(dtype))
        edited.append(f"unet.{id_to_name[id(proj)]}.weight")

    mean_rel = float(sum(rel_norms) / len(rel_norms)) if rel_norms else 0.0
    max_rel = max(rel_norms) if rel_norms else 0.0
    log.info(
        "UCE edited %d tensors (%d erase pairs, %d preserve); mean_rel=%.6f max_rel=%.6f",
        len(edited),
        len(erase_pairs),
        len(preserve_ctxs),
        mean_rel,
        max_rel,
    )
    return {
        "edited": edited,
        "metrics": {
            "n_erase_pairs": len(erase_pairs),
            "n_preserve": len(preserve_ctxs),
            "n_tensors": len(edited),
            "edit_rel_norm_mean": round(mean_rel, 6),
            "edit_rel_norm_max": round(max_rel, 6),
        },
    }
