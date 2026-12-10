# MIT License — Copyright (c) 2026 CEUniverse authors
# Literal transcription of TRCE Stage 1 (Chen et al., ICCV 2025, arXiv:2503.07389;
# https://github.com/ddgoodgood/TRCE, no licence stated) prepare_k_v + closed_form_refinement
# retained strictly under tests/reference/ as a unit-test / equivalence oracle.
"""Literal per-pair TRCE Stage 1 oracle."""
from __future__ import annotations

from typing import Any

import torch

from ceu.methods.trce_stage1 import find_substring_indices


@torch.no_grad()
def trce_stage1_reference_edit(
    backbone: Any,
    *,
    augmented_pairs: list[tuple[tuple[str, str], tuple[str, str]]],
    prior_cache_dict: dict[str, torch.Tensor],
    with_to_k: bool = True,
    preserve_scale: float = 0.01,
    lamb: float = 0.0,
    weight_scale: list[float] = (0.0, 1.0, 0.0, 0.0),
    align_keyword: bool = True,
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    ca_layers = backbone.cross_attn_layers()
    mats = [l.to_v for l in ca_layers] + ([l.to_k for l in ca_layers] if with_to_k else [])
    id_to_name = {id(m): n for n, m in backbone.unet.named_modules()}
    w0_list = [m.weight.detach().clone().to(dtype=dtype) for m in mats]

    all_contexts: list[torch.Tensor] = []
    all_valuess: list[list[torch.Tensor]] = []
    all_weight_base: list[list[float]] = []

    unique_texts = list(
        dict.fromkeys([old_item[0] for old_item, _ in augmented_pairs] + [new_item[0] for _, new_item in augmented_pairs])
    )
    cond_map: dict[str, torch.Tensor] = {}
    for start in range(0, len(unique_texts), 128):
        batch = unique_texts[start : start + 128]
        cond = backbone.encode(batch, grad=False)
        for idx, txt in enumerate(batch):
            cond_map[txt] = cond.tokens[idx].detach().to(dtype=dtype)

    for old_item, new_item in augmented_pairs:
        sentence_old, keyword_old = old_item
        sentence_new, _ = new_item
        emb_old = cond_map[sentence_old]
        emb_new = cond_map[sentence_new]
        seq_len = int(emb_old.shape[0])
        last_idx = seq_len - 1

        old_indices = [0, min(len(sentence_old.split()) + 1, last_idx), last_idx]
        new_indices = [0, min(len(sentence_new.split()) + 1, last_idx), last_idx]
        if align_keyword:
            kw_idx = [i for i in find_substring_indices(sentence_old, keyword_old) if i < seq_len]
            old_indices.extend(kw_idx)
            new_indices.extend([last_idx] * len(kw_idx))

        context = emb_old[old_indices]
        values_all = [emb_new[new_indices] @ w0.T for w0 in w0_list]
        weight_base = [1.0, 1.0, float(max(0, seq_len - len(sentence_old.split()) - 2)), 1.0]
        all_contexts.append(context)
        all_valuess.append(values_all)
        all_weight_base.append(weight_base)

    # Mirror run_trce_stage1.py:59 cache_dict[key] = train_preserve_scale * prior[key] + 0.0
    cache_dict = {k: float(preserve_scale) * v.to(dtype=dtype) for k, v in prior_cache_dict.items()}
    ws_init = list(weight_scale)

    out: dict[str, torch.Tensor] = {}
    for layer_num, (proj, w0) in enumerate(zip(mats, w0_list)):
        dev = w0.device
        mat1 = float(lamb) * w0
        mat2 = float(lamb) * torch.eye(w0.shape[1], dtype=dtype, device=dev)
        total_for_mat1 = torch.zeros_like(w0)
        total_for_mat2 = torch.zeros_like(mat2)

        ws = list(ws_init)
        for contexts, valuess, weight_base in zip(all_contexts, all_valuess, all_weight_base):
            if len(ws) < len(weight_base):
                ws.extend([ws[-1]] * (len(weight_base) - len(ws)))
            contexts_tensor = contexts.unsqueeze(-1)
            values_tensor = valuess[layer_num].unsqueeze(-1)
            for_mat1 = torch.bmm(values_tensor, contexts_tensor.permute(0, 2, 1))
            for_mat2 = torch.bmm(contexts_tensor, contexts_tensor.permute(0, 2, 1))
            for i in range(min(len(weight_base), contexts.shape[0])):
                total_for_mat1 += ws[i] * weight_base[i] * for_mat1[i]
                total_for_mat2 += ws[i] * weight_base[i] * for_mat2[i]

        total_for_mat1 /= len(all_contexts)
        total_for_mat2 /= len(all_contexts)
        total_for_mat1 += float(preserve_scale) * cache_dict[f"{layer_num}_for_mat1"].to(dev) / 3e4
        total_for_mat2 += float(preserve_scale) * cache_dict[f"{layer_num}_for_mat2"].to(dev) / 3e4
        total_for_mat1 += mat1
        total_for_mat2 += mat2

        w_new = total_for_mat1 @ torch.inverse(total_for_mat2)
        out[f"unet.{id_to_name[id(proj)]}.weight"] = w_new
    return out
