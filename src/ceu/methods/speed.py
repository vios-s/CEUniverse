# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room reimplementation of SPEED (Li et al., ICLR 2026, arXiv:2503.07392;
# https://github.com/Ouxiang-Li/SPEED, Apache-2.0) referencing train_erase_null.py.
"""SPEED null-space projected & in-prior constrained closed-form concept editor."""
from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from ceu.ops.closed_form import kmeans_euclidean, nullspace_projector, speed_solve_delta
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    params: Literal["V", "K", "KV"] = "V"
    retain_scale: float = 1.0
    lamb: float = 0.0
    threshold: float = 1e-1
    aug_num: int = 10
    disable_filter: bool = False
    num_null_clusters: int = 3
    nudity_all_tokens: Literal["auto", "always", "never"] = "auto"
    default_anchor: str = ""
    retain_csv: str | None = None
    retain_column: str = "concept"
    chunk_size: int = 128
    mini_batch: int = 8


def _resolve_anchors(spec: RunSpec, default_anchor: str) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor if spec.anchor != "" else default_anchor
        return [a] * len(spec.erase)
    if len(spec.anchor) != len(spec.erase):
        raise ValueError(
            f"anchor list length ({len(spec.anchor)}) must match erase length ({len(spec.erase)})"
        )
    return [a if a != "" else default_anchor for a in spec.anchor]


def _resolve_retain_texts(old_texts: list[str], spec: RunSpec, hparams: HParams) -> list[str]:
    if spec.preserve:
        raw = list(spec.preserve)
    elif hparams.retain_csv is not None:
        csv_path = Path(hparams.retain_csv)
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or hparams.retain_column not in reader.fieldnames:
                raise KeyError(
                    f"column {hparams.retain_column!r} not found in {csv_path} (cols={reader.fieldnames})"
                )
            vals = [str(row[hparams.retain_column]).strip() for row in reader if str(row[hparams.retain_column]).strip()]
        raw = list(dict.fromkeys(vals))
    else:
        return [""]

    patterns = [re.compile(r"\b" + re.escape(c.lower()) + r"\b") for c in old_texts]
    filtered = [t for t in raw if not any(p.search(t.lower()) for p in patterns)]
    return filtered if filtered else [""]


def _target_module_suffixes(params: Literal["V", "K", "KV"]) -> tuple[str, ...]:
    if params == "V":
        return ("attn2.to_v",)
    if params == "K":
        return ("attn2.to_k",)
    return ("attn2.to_k", "attn2.to_v")


def _select_target_modules(backbone: Any, params: Literal["V", "K", "KV"]) -> tuple[str, list[tuple[str, nn.Linear]]]:
    if getattr(backbone, "family", "sd_unet") == "flux_mmdit":
        targets: list[tuple[str, nn.Linear]] = [("context_embedder", backbone.transformer.context_embedder)]
        return "transformer.", targets
    suffixes = _target_module_suffixes(params)
    selected: list[tuple[str, nn.Linear]] = []
    for name, mod in backbone.unet.named_modules():
        if isinstance(mod, nn.Linear) and name.endswith(suffixes):
            selected.append((name, mod))
    return "unet.", selected


def _generate_perturbed_embs(
    ret_embs: torch.Tensor,
    P0_min: torch.Tensor,
    erase_weight: torch.Tensor,
    *,
    num_per_sample: int,
    mini_batch: int,
    gen: torch.Generator,
    noise_fn: Callable[[tuple[int, ...], torch.device, torch.dtype], torch.Tensor] | None = None,
) -> torch.Tensor:
    out_embs: list[torch.Tensor] = []
    norm_list: list[torch.Tensor] = []
    for i in range(0, ret_embs.size(0), mini_batch):
        mini = ret_embs[i : i + mini_batch]
        for _ in range(num_per_sample):
            if noise_fn is not None:
                noise = noise_fn(tuple(mini.shape), mini.device, mini.dtype)
            else:
                noise = torch.randn(
                    tuple(mini.shape), generator=gen, device="cpu", dtype=mini.dtype
                ).to(mini.device)
            perturbed = mini + noise @ P0_min
            out_embs.append(perturbed)
            norm_list.append((perturbed @ erase_weight.T).norm(dim=1))
    cat_embs = torch.cat(out_embs, dim=0)
    cat_norms = torch.cat(norm_list, dim=0)
    mask = cat_norms > cat_norms.mean()
    return cat_embs[mask]


@torch.no_grad()
def _run_speed(
    backbone: Any,
    spec: RunSpec,
    hparams: HParams,
    log: logging.Logger,
    *,
    solve_dtype: torch.dtype = torch.float64,
    keep_float64: bool = False,
    k2_override: torch.Tensor | None = None,
    perm_override: torch.Tensor | None = None,
    noise_fn: Callable[[tuple[int, ...], torch.device, torch.dtype], torch.Tensor] | None = None,
) -> dict[str, Any]:
    old_texts = list(spec.erase)
    anchor_texts = _resolve_anchors(spec, hparams.default_anchor)
    retain_texts = _resolve_retain_texts(old_texts, spec, hparams)

    unique_texts = list(dict.fromkeys([""] + old_texts + anchor_texts + retain_texts))
    cond_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for start in range(0, len(unique_texts), hparams.chunk_size):
        batch = unique_texts[start : start + hparams.chunk_size]
        cond = backbone.encode(batch, grad=False)
        for idx, txt in enumerate(batch):
            cond_map[txt] = (
                cond.tokens[idx].detach().to(dtype=solve_dtype),
                cond.mask[idx].detach(),
            )

    null_tokens, _ = cond_map[""]
    d_in = int(null_tokens.shape[1])
    dev = null_tokens.device

    if k2_override is not None:
        K2 = k2_override.to(device=dev, dtype=solve_dtype)
    else:
        n_null_c = min(int(hparams.num_null_clusters), max(1, int(null_tokens[1:].shape[0])))
        centers = kmeans_euclidean(
            null_tokens[1:],
            num_clusters=n_null_c,
            seed=int(spec.seed),
        ).to(device=dev, dtype=solve_dtype)
        K2 = torch.cat([null_tokens[0:1], centers], dim=0).T

    is_flux = getattr(backbone, "family", "sd_unet") == "flux_mmdit"
    # T5 has no start token and pads to 512 rows, so FLUX always uses the last subject token
    use_all_tokens = not is_flux and (
        hparams.nudity_all_tokens == "always"
        or (hparams.nudity_all_tokens == "auto" and old_texts == ["nudity"])
    )

    tt_list: list[torch.Tensor] = []
    at_list: list[torch.Tensor] = []
    for old_t, anc_t in zip(old_texts, anchor_texts):
        t_tok, t_mask = cond_map[old_t]
        a_tok, a_mask = cond_map[anc_t]
        if use_all_tokens:
            t_embs = t_tok[1:, :]
            a_embs = a_tok[1:, :]
        else:
            ti = max(0, int(t_mask.sum().item()) - 2)
            ai = max(0, int(a_mask.sum().item()) - 2)
            t_embs = t_tok[ti : ti + 1, :]
            a_embs = a_tok[ai : ai + 1, :]
        tt_list.append(t_embs.T @ t_embs)
        at_list.append(a_embs.T @ t_embs)

    sum_tt = torch.stack(tt_list, dim=0).mean(dim=0)
    sum_at = torch.stack(at_list, dim=0).mean(dim=0)

    if retain_texts == [""]:
        ret_embs = null_tokens[1:, :]
    else:
        ret_rows = []
        for rt in retain_texts:
            r_tok, r_mask = cond_map[rt]
            ri = max(0, int(r_mask.sum().item()) - 2)
            ret_rows.append(r_tok[ri, :])
        ret_embs = torch.stack(ret_rows, dim=0)

    gen = torch.Generator(device="cpu").manual_seed(int(spec.seed))
    if perm_override is not None:
        perm = perm_override.to(device="cpu", dtype=torch.long)
    else:
        perm = torch.randperm(ret_embs.size(0), generator=gen)
    ret_embs = ret_embs[perm.to(ret_embs.device)]

    prefix, targets = _select_target_modules(backbone, hparams.params)
    if not targets:
        raise RuntimeError(f"no target modules found for params={hparams.params!r}")

    eye_d = torch.eye(d_in, dtype=solve_dtype, device=dev)
    edited: list[str] = []
    rel_norms: list[float] = []
    null_dims: list[int] = []
    out_weights: dict[str, torch.Tensor] = {}

    for mod_name, proj in targets:
        if not is_flux and proj.bias is not None:
            raise ValueError(f"expected bias-free cross-attn linear, got bias on {mod_name}")
        orig_dtype = proj.weight.dtype
        W = proj.weight.detach().to(device=dev, dtype=solve_dtype)

        erase_weight = torch.linalg.solve((eye_d + sum_tt).T, (W @ (sum_at - sum_tt)).T).T
        _, _, vh = torch.linalg.svd(W, full_matrices=False)
        v_min = vh[-1:, :].T
        P0_min = v_min @ v_min.T

        if hparams.aug_num > 0 and not hparams.disable_filter:
            wnorm = (ret_embs @ erase_weight.T).norm(dim=1)
            mask = wnorm > wnorm.mean()
            layer_ret = ret_embs[mask] if bool(mask.any()) else ret_embs
        else:
            layer_ret = ret_embs

        cov_accum = torch.zeros((d_in, d_in), dtype=solve_dtype, device=dev)
        valid_num = 0
        for j in range(0, layer_ret.size(0), hparams.chunk_size):
            chunk = layer_ret[j : j + hparams.chunk_size]
            if hparams.aug_num > 0:
                pert = _generate_perturbed_embs(
                    chunk,
                    P0_min,
                    erase_weight,
                    num_per_sample=hparams.aug_num,
                    mini_batch=hparams.mini_batch,
                    gen=gen,
                    noise_fn=noise_fn,
                )
                if pert.size(0) > 0:
                    chunk = torch.cat([chunk, pert], dim=0)
            valid_num += int(chunk.shape[0])
            cov_accum.add_(chunk.T @ chunk)
        cov_ret = cov_accum / max(valid_num, 1)

        if solve_dtype == torch.float64:
            P, null_dim = nullspace_projector(cov_ret, hparams.threshold)
            delta_W = speed_solve_delta(
                W,
                sum_tt,
                sum_at,
                P,
                K2,
                retain_scale=hparams.retain_scale,
                lamb=hparams.lamb,
            )
        else:
            u, s, _ = torch.linalg.svd(cov_ret, full_matrices=True)
            mask_null = s < float(hparams.threshold)
            u_null = u[:, mask_null]
            null_dim = int(u_null.shape[1])
            P = u_null @ u_null.T
            if float(P.abs().max().item()) == 0.0:
                delta_W = torch.zeros_like(W)
            else:
                M = torch.inverse(sum_tt @ P + float(hparams.retain_scale) * eye_d)
                eye_k = torch.eye(K2.shape[1], dtype=solve_dtype, device=dev)
                inner = torch.inverse(K2.T @ P @ M @ K2 + float(hparams.lamb) * eye_k)
                delta_W = W @ (sum_at - sum_tt) @ P @ (eye_d - M @ K2 @ inner @ K2.T @ P) @ M

        W_new = W + delta_W
        rel = float((W_new - W).norm().item() / max(W.norm().item(), 1e-12))
        rel_norms.append(rel)
        null_dims.append(null_dim)
        full_key = f"{prefix}{mod_name}.weight"
        edited.append(full_key)
        out_weights[full_key] = W_new if keep_float64 else W_new.to(orig_dtype)
        if not keep_float64:
            proj.weight.data.copy_(W_new.to(orig_dtype))

    mean_rel = float(sum(rel_norms) / len(rel_norms)) if rel_norms else 0.0
    max_rel = max(rel_norms) if rel_norms else 0.0
    mean_null_dim = float(sum(null_dims) / len(null_dims)) if null_dims else 0.0
    log.info(
        "SPEED edited %d tensors (params=%s, n_erase=%d, n_retain=%d); mean_null_dim=%.1f mean_rel=%.6f max_rel=%.6f",
        len(edited),
        hparams.params,
        len(old_texts),
        len(retain_texts),
        mean_null_dim,
        mean_rel,
        max_rel,
    )
    return {
        "edited": edited,
        "weights": out_weights,
        "metrics": {
            "n_edited_tensors": len(edited),
            "n_erase": len(old_texts),
            "n_retain": len(retain_texts),
            "mean_null_dim": round(mean_null_dim, 2),
            "mean_edit_rel_norm": round(mean_rel, 6),
            "max_edit_rel_norm": round(max_rel, 6),
        },
    }


@torch.no_grad()
def run(backbone: Any, spec: RunSpec, hparams: HParams, log: logging.Logger) -> dict[str, Any]:
    res = _run_speed(backbone, spec, hparams, log, solve_dtype=torch.float64, keep_float64=False)
    return {"edited": res["edited"], "metrics": res["metrics"]}
