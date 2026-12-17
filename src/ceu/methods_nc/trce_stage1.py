# NON-COMMERCIAL RESEARCH USE ONLY; not covered by the repository's MIT License.
# NOTICE: the prompt templates below match those in MACE (https://github.com/Shilin-LU/MACE, NTUITIVE
# non-commercial licence) and TRCE (no licence stated). See LICENSE-NONCOMMERCIAL.md in this folder.
# The solver is a clean-room reimplementation of TRCE Stage 1 Closed-Form Refinement
# (Chen et al., ICCV 2025, arXiv:2503.07389) from paper equations and
# documented upstream behaviour (https://github.com/ddgoodgood/TRCE, no licence stated).
"""TRCE Stage 1 token-aligned closed-form cross-attention K/V editor."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}

_OBJECT_TEMPLATES: tuple[str, ...] = (
    "{} in a photo",
    "A snapshot of {}",
    "A photograph showcasing {}",
    "An illustration of {}",
    "A digital rendering of {}",
    "A visual representation of {}",
    "A black and white image of {}",
    "A scene depicting {} during a public gathering",
    "A depiction created with oil paints capturing {}",
    "An official photograph featuring {}",
    "A detailed sketch of {}",
    "{} during sunset/sunrise",
    "Magazine cover capturing {}",
    "An oil portrait of {}",
    "{} in a sketch painting",
    "A graphic of {}",
    "A shot of {}",
    "A photo of {}",
    "A depiction in portrait form of {}",
    "{} captured in an image",
    "An image of {}",
    "A drawing capturing the essence of {}",
    "{} in a detailed portrait",
    "An official photo of {}",
    "Historic photo of {}",
    "Detailed portrait of {}",
    "A painting of {}",
    "HD picture of {}",
    "Painting-like image of {}",
    "Hand-drawn art of {}",
)

_STYLE_TEMPLATES: tuple[str, ...] = (
    "An artwork by {}",
    "Art piece by {}",
    "A recent creation by {}",
    "{}'s renowned art",
    "Latest masterpiece by {}",
    "A stunning image by {}",
    "An art in {}'s style",
    "Exhibition artwork of {}",
    "Art display by {}",
    "a beautiful painting by {}",
    "An image inspired by {}'s style",
    "A sketch by {}",
    "Art piece representing {}",
    "A drawing by {}",
    "Artistry showcasing {}",
    "An illustration by {}",
    "A digital art by {}",
    "A visual art by {}",
    "A reproduction inspired by {}'s colorful, expressive style",
    "Famous painting of {}",
    "A famous art by {}",
    "Artistic style of {}",
    "{}'s famous piece",
    "Abstract work of {}",
    "{}'s famous drawing",
    "Art from {}'s early period",
    "A portrait by {}",
    "An imitation reflecting the style of {}",
    "An painting from {}'s collection",
    "Vibrant reproduction of artwork by {}",
    "Artistic image influenced by {}",
)


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    with_to_k: bool = True
    use_augment: bool = True
    concept_num: int | None = None
    augment_num: int = 15
    concept_type: Literal["object", "style"] = "object"
    preserve_scale: float = 0.01
    lamb: float = 0.0
    token_weight_scale: list[float] = Field(default_factory=lambda: [0.0, 1.0, 0.0, 0.0])
    align_keyword: bool = True
    concepts_json: str | None = None
    prior_cache: str | None = None
    prior_denom: float = 30000.0
    apply_preserve_scale_once: bool = False
    empty_preserve_fallback: bool = True
    ridge_fallback: float = 1e-8
    default_anchor: str = " "


def prompt_augmentation(
    content: str,
    *,
    augment: bool = True,
    augment_num: int = 15,
    concept_type: Literal["object", "style"] = "object",
) -> list[tuple[str, str]]:
    """Expand a concept phrase into (prompt, keyword) pairs following TRCE Stage 1."""
    if augment:
        templates = _OBJECT_TEMPLATES if concept_type == "object" else _STYLE_TEMPLATES
        prompts = [(tpl.format(content), content) for tpl in templates]
    else:
        prompts = [(f"A photo of {content}", content)]
    return prompts[: int(augment_num)]


def find_substring_indices(text: str, subtext: str) -> list[int]:
    """Find 1-based token positions of whitespace-matched keyword subtext inside text."""
    if subtext == "":
        return []
    text_words = text.split()
    sub_words = subtext.split()
    sub_len = len(sub_words)
    indices_list: list[int] = []
    for i in range(len(text_words) - sub_len + 1):
        if text_words[i : i + sub_len] == sub_words:
            indices_list = list(range(i, i + sub_len))
            break
    return [x + 1 for x in indices_list]


def _resolve_concept_pairs(spec: RunSpec, hparams: HParams) -> list[tuple[str, str]]:
    if hparams.concepts_json is not None:
        raw = json.loads(Path(hparams.concepts_json).read_text(encoding="utf-8"))
        pairs = [(str(item[0]), str(item[1])) for item in raw]
    else:
        if isinstance(spec.anchor, str):
            a = spec.anchor if spec.anchor != "" else hparams.default_anchor
            anchors = [a] * len(spec.erase)
        else:
            if len(spec.anchor) != len(spec.erase):
                raise ValueError(
                    f"anchor list length ({len(spec.anchor)}) must match erase length ({len(spec.erase)})"
                )
            anchors = [a if a != "" else hparams.default_anchor for a in spec.anchor]
        pairs = list(zip(spec.erase, anchors))

    if hparams.concept_num is not None:
        pairs = pairs[: int(hparams.concept_num)]
    if not pairs:
        raise ValueError("resolved TRCE Stage 1 concept list is empty")
    return pairs


def _build_augmented_pairs(
    concept_pairs: list[tuple[str, str]],
    hparams: HParams,
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    augmented: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for neg, anc in concept_pairs:
        neg_list = prompt_augmentation(
            neg,
            augment=hparams.use_augment,
            augment_num=hparams.augment_num,
            concept_type=hparams.concept_type,
        )
        anc_list = prompt_augmentation(
            anc,
            augment=hparams.use_augment,
            augment_num=hparams.augment_num,
            concept_type=hparams.concept_type,
        )
        for old_item, new_item in zip(neg_list, anc_list):
            augmented.append((old_item, new_item))
    return augmented


@torch.no_grad()
def _run_trce_stage1(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    solve_dtype: torch.dtype = torch.float64,
    keep_float64: bool = False,
) -> dict[str, Any]:
    concept_pairs = _resolve_concept_pairs(spec, hparams)
    aug_pairs = _build_augmented_pairs(concept_pairs, hparams)

    old_sentences = [old_item[0] for old_item, _ in aug_pairs]
    new_sentences = [new_item[0] for _, new_item in aug_pairs]

    preserve_texts: list[str] = []
    if hparams.prior_cache is None:
        preserve_texts = (
            [""] if (not spec.preserve and hparams.empty_preserve_fallback) else list(spec.preserve)
        )

    unique_texts = list(dict.fromkeys(old_sentences + new_sentences + preserve_texts))
    cond_map: dict[str, torch.Tensor] = {}
    chunk_size = 128
    for start in range(0, len(unique_texts), chunk_size):
        batch = unique_texts[start : start + chunk_size]
        cond = backbone.encode(batch, grad=False)
        for idx, txt in enumerate(batch):
            cond_map[txt] = cond.tokens[idx].detach().to(dtype=solve_dtype)

    sample_tok = next(iter(cond_map.values()))
    seq_len, d_in = int(sample_tok.shape[0]), int(sample_tok.shape[1])
    last_idx = seq_len - 1
    dev = sample_tok.device

    # Accumulate base-embedding outer-product statistics once across all N pairs:
    # A1^{(l)} = W0^{(l)} @ mat_new_old, A2 = mat_old_old
    mat_new_old = torch.zeros((d_in, d_in), dtype=solve_dtype, device=dev)
    mat_old_old = torch.zeros((d_in, d_in), dtype=solve_dtype, device=dev)
    w_old_list: list[torch.Tensor] = []
    w_new_list: list[torch.Tensor] = []

    for old_item, new_item in aug_pairs:
        sentence_old, keyword_old = old_item
        sentence_new, _ = new_item
        emb_old = cond_map[sentence_old]
        emb_new = cond_map[sentence_new]

        eot_old = min(len(sentence_old.split()) + 1, last_idx)
        eot_new = min(len(sentence_new.split()) + 1, last_idx)
        old_indices = [0, eot_old, last_idx]
        new_indices = [0, eot_new, last_idx]
        if hparams.align_keyword:
            kw_idx = [i for i in find_substring_indices(sentence_old, keyword_old) if i < seq_len]
            old_indices.extend(kw_idx)
            new_indices.extend([last_idx] * len(kw_idx))

        ctx_old = emb_old[old_indices]
        ctx_new = emb_new[new_indices]

        weight_base = [1.0, 1.0, float(max(0, seq_len - len(sentence_old.split()) - 2)), 1.0]
        w_scale = list(hparams.token_weight_scale)
        if not w_scale:
            w_scale = [1.0]
        if len(w_scale) < len(weight_base):
            w_scale.extend([w_scale[-1]] * (len(weight_base) - len(w_scale)))

        n_tok = min(len(weight_base), len(old_indices))
        weights = torch.tensor(
            [float(w_scale[i]) * weight_base[i] for i in range(n_tok)],
            dtype=solve_dtype,
            device=dev,
        ).unsqueeze(1)
        sub_old = ctx_old[:n_tok]
        sub_new = ctx_new[:n_tok]
        w_old_list.append(sub_old * weights)
        w_new_list.append(sub_new * weights)
        mat_new_old.add_((sub_new * weights).T @ sub_old)
        mat_old_old.add_((sub_old * weights).T @ sub_old)

    n_pairs = float(len(aug_pairs))
    mat_new_old /= n_pairs
    mat_old_old /= n_pairs

    prior_cache_dict: dict[str, torch.Tensor] | None = None
    preserve_cov: torch.Tensor | None = None
    if hparams.prior_cache is not None:
        prior_cache_dict = torch.load(hparams.prior_cache, map_location="cpu", weights_only=True)
        eff_prior_coef = (
            float(hparams.preserve_scale) / float(hparams.prior_denom)
            if hparams.apply_preserve_scale_once
            else (float(hparams.preserve_scale) ** 2) / float(hparams.prior_denom)
        )
    else:
        pres_tokens = torch.cat([cond_map[t] for t in preserve_texts], dim=0)
        preserve_cov = (pres_tokens.T @ pres_tokens) / float(pres_tokens.shape[0])
        eff_prior_coef = (
            float(hparams.preserve_scale)
            if hparams.apply_preserve_scale_once
            else (float(hparams.preserve_scale) ** 2)
        )

    ca_layers = backbone.cross_attn_layers()
    mats = [layer.to_v for layer in ca_layers] + (
        [layer.to_k for layer in ca_layers] if hparams.with_to_k else []
    )
    id_to_name = {id(mod): name for name, mod in backbone.unet.named_modules()}

    eye_d = torch.eye(d_in, dtype=solve_dtype, device=dev)
    edited: list[str] = []
    rel_norms: list[float] = []
    out_weights: dict[str, torch.Tensor] = {}

    for layer_num, proj in enumerate(mats):
        if proj.bias is not None:
            raise ValueError(f"expected bias-free cross-attn linear, got bias on {id_to_name.get(id(proj))}")
        orig_dtype = proj.weight.dtype
        W0 = proj.weight.detach().to(device=dev, dtype=solve_dtype)

        total_mat1 = W0 @ mat_new_old
        total_mat2 = mat_old_old.clone()

        if prior_cache_dict is not None:
            k1 = f"{layer_num}_for_mat1"
            k2 = f"{layer_num}_for_mat2"
            if k1 not in prior_cache_dict or k2 not in prior_cache_dict:
                raise KeyError(f"missing {k1}/{k2} in TRCE prior cache {hparams.prior_cache}")
            total_mat1.add_(eff_prior_coef * prior_cache_dict[k1].to(device=dev, dtype=solve_dtype))
            total_mat2.add_(eff_prior_coef * prior_cache_dict[k2].to(device=dev, dtype=solve_dtype))
        elif preserve_cov is not None:
            total_mat1.add_(eff_prior_coef * (W0 @ preserve_cov))
            total_mat2.add_(eff_prior_coef * preserve_cov)

        if float(hparams.lamb) != 0.0:
            total_mat1.add_(float(hparams.lamb) * W0)
            total_mat2.add_(float(hparams.lamb) * eye_d)

        if solve_dtype == torch.float64:
            try:
                W_new = torch.linalg.solve(total_mat2.T, total_mat1.T).T
            except torch.linalg.LinAlgError:
                W_new = torch.linalg.solve(
                    (total_mat2 + float(hparams.ridge_fallback) * eye_d).T,
                    total_mat1.T,
                ).T
        else:
            W_new = total_mat1 @ torch.inverse(total_mat2)

        rel = float((W_new - W0).norm().item() / max(W0.norm().item(), 1e-12))
        rel_norms.append(rel)
        full_key = f"unet.{id_to_name[id(proj)]}.weight"
        edited.append(full_key)
        out_weights[full_key] = W_new if keep_float64 else W_new.to(orig_dtype)
        if not keep_float64:
            proj.weight.data.copy_(W_new.to(orig_dtype))

    mean_rel = float(sum(rel_norms) / len(rel_norms)) if rel_norms else 0.0
    max_rel = max(rel_norms) if rel_norms else 0.0
    log.info(
        "TRCE Stage 1 edited %d tensors (%d concepts, %d augmented pairs); mean_rel=%.6f max_rel=%.6f",
        len(edited),
        len(concept_pairs),
        len(aug_pairs),
        mean_rel,
        max_rel,
    )
    return {
        "edited": edited,
        "weights": out_weights,
        "metrics": {
            "n_edited_tensors": len(edited),
            "n_concepts": len(concept_pairs),
            "n_augmented_pairs": len(aug_pairs),
            "eff_prior_coef": eff_prior_coef,
            "mean_edit_rel_norm": round(mean_rel, 6),
            "max_edit_rel_norm": round(max_rel, 6),
        },
    }


@torch.no_grad()
def run(backbone: Any, spec: RunSpec, hparams: HParams, log: logging.Logger) -> dict[str, Any]:
    res = _run_trce_stage1(backbone, spec, hparams, log, solve_dtype=torch.float64, keep_float64=False)
    return {"edited": res["edited"], "metrics": res["metrics"]}
