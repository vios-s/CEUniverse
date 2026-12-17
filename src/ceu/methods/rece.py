# MIT License — Copyright (c) 2026 CEUniverse authors
# Reimplementation of Reliable and Efficient Concept Erasure (RECE)
# (Gong et al., ECCV 2024, arXiv:2407.12383; https://github.com/CharlesGong12/RECE, Apache-2.0)
# referencing train.py, utils/embedding_calculation/close_form_emb.py::close_form_emb_regzero,
# and erase_methods/uce.py::edit_model_adversarial.
"""Reliable and Efficient Concept Erasure (RECE) iterative closed-form editor."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from pydantic import BaseModel, ConfigDict, Field

from ceu.methods import uce
from ceu.ops.closed_form import NormalEquations
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = 3
    regular_scale: float = 0.1
    lamb: float = 0.1
    erase_scale: float = 1.0
    preserve_scale: float = 0.1
    with_to_k: bool = True
    technique: str = "replace"
    uce_init: str = "run"
    uce_hparams: dict[str, Any] = Field(default_factory=dict)
    default_anchor: str | None = None


def _resolve_rece_anchors(spec: RunSpec, default_anchor: str | None) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor if spec.anchor != "" else (default_anchor if default_anchor is not None else " ")
        return [a] * len(spec.erase)
    if len(spec.anchor) != len(spec.erase):
        raise ValueError(
            f"anchor list length ({len(spec.anchor)}) must match erase length ({len(spec.erase)})"
        )
    fallback = default_anchor if default_anchor is not None else " "
    return [a if a != "" else fallback for a in spec.anchor]


@torch.no_grad()
def _compute_adv_embeddings(
    cur_weights: list[torch.Tensor],
    base_weights: list[torch.Tensor],
    concept_embs: list[torch.Tensor],
    regular_scale: float,
) -> list[torch.Tensor]:
    """Solve (reg * I + sum_l W_l^T W_l) coef = sum_l W_l^T W0_l in float64 and return c @ coef^T."""
    d_in = base_weights[0].shape[1]
    device = base_weights[0].device
    eye = torch.eye(d_in, dtype=torch.float64, device=device)
    m1 = float(regular_scale) * eye
    m2 = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
    for W_cur, W_base in zip(cur_weights, base_weights):
        m1.add_(W_cur.T @ W_cur)
        m2.add_(W_cur.T @ W_base)
    coef = torch.linalg.solve(m1, m2)
    return [c_emb @ coef.T for c_emb in concept_embs]


@torch.no_grad()
def _run_rece_epochs(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    keep_float64: bool = False,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    if hparams.technique != "replace":
        raise ValueError(f"RECE only supports technique='replace', got {hparams.technique!r}")
    if hparams.epochs < 0:
        raise ValueError(f"RECE epochs must be >= 0, got {hparams.epochs}")

    is_flux = getattr(backbone, "family", "sd_unet") == "flux_mmdit"
    if is_flux:
        mats = [backbone.transformer.context_embedder]
        keys = ["transformer.context_embedder.weight"]
        id_to_name = {id(backbone.transformer.context_embedder): "context_embedder"}
    else:
        ca_layers = backbone.cross_attn_layers()
        mats = [layer.to_v for layer in ca_layers] + (
            [layer.to_k for layer in ca_layers] if hparams.with_to_k else []
        )
        id_to_name = {id(mod): name for name, mod in backbone.unet.named_modules()}
        keys = [f"unet.{id_to_name[id(proj)]}.weight" for proj in mats]

    # Snapshot original unedited base weights W0 before applying UCE initialisation.
    w0_list = [proj.weight.detach().to(torch.float64).clone() for proj in mats]

    if hparams.uce_init == "run":
        uce_hp = uce.HParams.model_validate(hparams.uce_hparams)
        uce_res = uce.run(backbone, spec, uce_hp, log)
    else:
        init_path = Path(hparams.uce_init)
        backbone.load_delta(init_path, strict_base=True)
        with safe_open(str(init_path / "edited.safetensors"), framework="pt") as f:
            uce_res = {"init_delta": str(init_path), "edited": list(f.keys())}

    w_cur_list = [proj.weight.detach().to(torch.float64).clone() for proj in mats]

    erase_texts = list(spec.erase)
    new_texts = _resolve_rece_anchors(spec, hparams.default_anchor)
    retain_texts = list(spec.preserve) if spec.preserve else [" "] * len(erase_texts)

    if hparams.epochs > 0:
        unique_texts = list(dict.fromkeys(erase_texts + new_texts + retain_texts))
        cond = backbone.encode(unique_texts, grad=False)
        idx_map = {t: i for i, t in enumerate(unique_texts)}
        rows = {t: cond.tokens[i].to(torch.float64) for t, i in idx_map.items()}
        if getattr(backbone, "family", "sd_unet") == "flux_mmdit":
            rows = {t: uce.last_subject_token(rows[t], cond.mask[i]) for t, i in idx_map.items()}
        erase_embs = [rows[t] for t in erase_texts]
        new_embs = [rows[t] for t in new_texts]
        retain_embs = [rows[t] for t in retain_texts]
    else:
        erase_embs, new_embs, retain_embs = [], [], []

    epoch_edit_rel_mean: list[float] = []
    epoch_edit_rel_max: list[float] = []
    adv_emb_norms: list[list[float]] = []

    for epoch in range(hparams.epochs):
        adv_embs = _compute_adv_embeddings(
            w_cur_list, w0_list, erase_embs, regular_scale=hparams.regular_scale
        )
        adv_emb_norms.append([round(float(a.norm().item()), 6) for a in adv_embs])

        epoch_rels: list[float] = []
        next_weights: list[torch.Tensor] = []
        for proj, W_cur in zip(mats, w_cur_list):
            if not is_flux and proj.bias is not None:
                raise ValueError(
                    f"expected bias-free cross-attn linear, got bias on {id_to_name.get(id(proj))}"
                )
            neq = NormalEquations(d_out=W_cur.shape[0], d_in=W_cur.shape[1], device=W_cur.device)
            for adv, new_emb in zip(adv_embs, new_embs):
                neq.add_erase(adv, new_emb @ W_cur.T, scale=hparams.erase_scale)
            for r_emb in retain_embs:
                neq.add_preserve(r_emb, W_cur, scale=hparams.preserve_scale)
            W_new = neq.solve(W_cur, lamb=hparams.lamb)
            rel = float((W_new - W_cur).norm().item() / max(W_cur.norm().item(), 1e-12))
            epoch_rels.append(rel)
            if keep_float64:
                next_weights.append(W_new)
            else:
                casted = W_new.to(proj.weight.dtype)
                proj.weight.data.copy_(casted)
                next_weights.append(proj.weight.detach().to(torch.float64))
        w_cur_list = next_weights
        mean_r = float(sum(epoch_rels) / len(epoch_rels)) if epoch_rels else 0.0
        max_r = max(epoch_rels) if epoch_rels else 0.0
        epoch_edit_rel_mean.append(round(mean_r, 6))
        epoch_edit_rel_max.append(round(max_r, 6))
        log.info(
            "RECE epoch %d/%d: mean_rel=%.6f max_rel=%.6f",
            epoch + 1,
            hparams.epochs,
            mean_r,
            max_r,
        )

    final_map = {k: w for k, w in zip(keys, w_cur_list)}
    all_edited = list(dict.fromkeys([*uce_res["edited"], *keys]))
    summary = {
        "edited": all_edited,
        "metrics": {
            "n_epochs": hparams.epochs,
            "n_erase_pairs": len(erase_texts),
            "n_retain": len(retain_texts),
            "n_tensors": len(keys),
            "uce_init": hparams.uce_init,
            "epoch_edit_rel_norm_mean": epoch_edit_rel_mean,
            "epoch_edit_rel_norm_max": epoch_edit_rel_max,
            "adv_emb_norm_per_epoch": adv_emb_norms,
            "uce_metrics": uce_res.get("metrics") if isinstance(uce_res, dict) else None,
        },
    }
    return summary, final_map


@torch.no_grad()
def run(backbone: Any, spec: RunSpec, hparams: HParams, log: logging.Logger) -> dict[str, Any]:
    summary, _ = _run_rece_epochs(backbone, spec, hparams, log, keep_float64=False)
    return summary
