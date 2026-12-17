# MIT License — Copyright (c) 2026 CEUniverse authors
"""Independent check for TRCE Stage 1, derived from the paper's equations and the authors' `cfr_utils.py`.

Contains no upstream code. The edited matrix W' is the minimiser of a weighted least-squares problem,

    (1/N) sum_n sum_i s_i b_{n,i} ||W' e_old - W0 e_new||^2
        + (p^2 / 30000) * prior(W') + lamb * ||W' - W0||^2,

so each term is written as a block of scaled rows of one stacked system X W'^T = Y and solved by QR.
The implementation instead accumulates normal equations and solves those.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch

PRIOR_PROMPTS = 30000.0


def _token_rows(old: tuple[str, str], new: tuple[str, str], last: int, align: bool) -> list[tuple[int, int, float]]:
    """(old position, new position, b_{n,i}) for start, first end, final padding and first keyword token."""
    words_old, words_new, keyword = old[0].split(), new[0].split(), old[1].split()
    rows = [
        (0, 0, 1.0),
        (min(len(words_old) + 1, last), min(len(words_new) + 1, last), 1.0),
        (last, last, float(max(0, last - 1 - len(words_old)))),
    ]
    if align and keyword:
        n = len(keyword)
        start = next((i for i in range(len(words_old)) if words_old[i : i + n] == keyword), None)
        if start is not None and start + 1 <= last:
            rows.append((start + 1, last, 1.0))
    return rows


@torch.no_grad()
def trce_stage1_reference_edit(
    backbone: Any,
    *,
    augmented_pairs: list[tuple[tuple[str, str], tuple[str, str]]],
    prior_cache_dict: dict[str, torch.Tensor],
    with_to_k: bool = True,
    preserve_scale: float = 0.01,
    lamb: float = 0.0,
    weight_scale: Sequence[float] = (0.0, 1.0, 0.0, 0.0),
    align_keyword: bool = True,
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    """Return ``{"unet.<name>.weight": W'}`` for every cross-attention V (then K) projection."""
    # Same batch as the implementation: float32 encoder rounding (~1e-6) depends on it and would hide solve errors.
    texts = list(dict.fromkeys(pair[side][0] for side in (0, 1) for pair in augmented_pairs))
    emb = dict(zip(texts, backbone.encode(texts, grad=False).tokens.to(dtype)))

    x_rows, target_rows = [], []
    for old, new in augmented_pairs:
        e_old, e_new = emb[old[0]], emb[new[0]]
        for (i_old, i_new, base), scale in zip(
            _token_rows(old, new, e_old.shape[0] - 1, align_keyword), weight_scale
        ):
            root = (scale * base / len(augmented_pairs)) ** 0.5
            x_rows.append(root * e_old[i_old])
            target_rows.append(root * e_new[i_new])
    x_erase, target_erase = torch.stack(x_rows), torch.stack(target_rows)

    names = {id(m): n for n, m in backbone.unet.named_modules()}
    layers = backbone.cross_attn_layers()
    projections = [layer.to_v for layer in layers] + ([layer.to_k for layer in layers] if with_to_k else [])

    out: dict[str, torch.Tensor] = {}
    for idx, proj in enumerate(projections):
        w0 = proj.weight.detach().to(dtype)
        p1 = prior_cache_dict[f"{idx}_for_mat1"].to(w0)
        p2 = prior_cache_dict[f"{idx}_for_mat2"].to(w0)
        # The prior is tr(W P2 W^T) - 2 tr(W P1^T). With P2 = R^T R its rows are X = R, Y = R^{-T} P1^T.
        evals, evecs = torch.linalg.eigh((p2 + p2.T) / 2)
        keep = evals > evals.max() * torch.finfo(dtype).eps * len(evals)
        sqrt, basis = evals[keep].sqrt().unsqueeze(1), evecs[:, keep].T
        c = preserve_scale / PRIOR_PROMPTS**0.5
        x = [x_erase, c * sqrt * basis]
        y = [target_erase @ w0.T, c * (basis @ p1.T) / sqrt]
        if lamb:
            x.append(lamb**0.5 * torch.eye(w0.shape[1]).to(w0))
            y.append(lamb**0.5 * w0.T)
        q, r = torch.linalg.qr(torch.cat(x))
        out[f"unet.{names[id(proj)]}.weight"] = torch.linalg.solve_triangular(r, q.T @ torch.cat(y), upper=True).T
    return out
