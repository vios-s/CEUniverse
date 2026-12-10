# Apache License 2.0 / MIT License — Copyright (c) 2026 CEUniverse authors
# Literal transcription of Ouxiang-Li/SPEED::train_erase_null.py (Apache-2.0)
# retained under tests/reference/ strictly as an equivalence oracle for unit tests.
"""Literal per-layer SPEED null-space projection oracle."""
from __future__ import annotations

import re
from typing import Any, Callable, Literal

import torch
import torch.nn as nn


@torch.no_grad()
def speed_reference_edit(
    backbone: Any,
    *,
    target_concepts: list[str],
    anchor_concepts: list[str],
    retain_texts: list[str],
    K2: torch.Tensor,
    perm: torch.Tensor | None = None,
    noise_fn: Callable[[tuple[int, ...], torch.device, torch.dtype], torch.Tensor] | None = None,
    params: Literal["V", "K", "KV"] = "V",
    aug_num: int = 10,
    threshold: float = 0.1,
    retain_scale: float = 1.0,
    lamb: float = 0.0,
    disable_filter: bool = False,
    chunk_size: int = 128,
    mini_batch: int = 8,
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    suffixes = ("attn2.to_v",) if params == "V" else ("attn2.to_k",) if params == "K" else ("attn2.to_k", "attn2.to_v")
    edit_mods = [(n, m) for n, m in backbone.unet.named_modules() if isinstance(m, nn.Linear) and n.endswith(suffixes)]

    dev = next(backbone.unet.parameters()).device
    d_in = int(K2.shape[0])
    I = torch.eye(d_in, dtype=dtype, device=dev)
    I2 = torch.eye(int(K2.shape[1]), dtype=dtype, device=dev)
    K2_d = K2.to(device=dev, dtype=dtype)

    sum_at_list, sum_tt_list = [], []
    for t_txt, a_txt in zip(target_concepts, anchor_concepts):
        tc = backbone.encode([t_txt], grad=False)
        ac = backbone.encode([a_txt], grad=False)
        t_emb = tc.tokens[0].to(dtype=dtype)
        a_emb = ac.tokens[0].to(dtype=dtype)
        if target_concepts == ["nudity"]:
            t_emb = t_emb[1:, :]
            a_emb = a_emb[1:, :]
        else:
            ti = int(tc.mask[0].sum().item()) - 2
            ai = int(ac.mask[0].sum().item()) - 2
            t_emb = t_emb[[ti], :]
            a_emb = a_emb[[ai], :]
        sum_tt_list.append(t_emb.T @ t_emb)
        sum_at_list.append(a_emb.T @ t_emb)
    sum_tt = torch.stack(sum_tt_list).mean(0)
    sum_at = torch.stack(sum_at_list).mean(0)

    ret_filtered = [
        t
        for t in retain_texts
        if not any(re.search(r"\b" + re.escape(c.lower()) + r"\b", t.lower()) for c in target_concepts)
    ]
    if not ret_filtered:
        ret_filtered = [""]
    last_ret = []
    if ret_filtered == [""]:
        rc = backbone.encode([""], grad=False)
        last_ret.append(rc.tokens[:, 1:, :].to(dtype=dtype).permute(1, 0, 2))
    else:
        for j in range(0, len(ret_filtered), chunk_size):
            rc = backbone.encode(ret_filtered[j : j + chunk_size], grad=False)
            re_tok = rc.tokens.to(dtype=dtype)
            idx = rc.mask.sum(1).long() - 2
            last_ret.append(re_tok[torch.arange(re_tok.size(0)), idx].unsqueeze(1))
    last_ret_embs = torch.cat(last_ret, dim=0)
    if perm is not None:
        last_ret_embs = last_ret_embs[perm.to(last_ret_embs.device)]

    out: dict[str, torch.Tensor] = {}
    for name, mod in edit_mods:
        W = mod.weight.detach().clone().to(device=dev, dtype=dtype)
        erase_w = W @ (sum_at - sum_tt) @ torch.inverse(I + sum_tt)
        _, _, vh0 = torch.linalg.svd(W, full_matrices=False)
        P0_min = vh0[-1:, :].T @ vh0[-1:, :]

        if aug_num > 0 and not disable_filter:
            wn = torch.matmul(last_ret_embs.squeeze(1), erase_w.T).norm(dim=1)
            m = wn > wn.mean()
            layer_ret = last_ret_embs[m] if bool(m.any()) else last_ret_embs
        else:
            layer_ret = last_ret_embs

        sum_ret_chunks = []
        valid_num = 0
        for j in range(0, len(layer_ret), chunk_size):
            ch = layer_ret[j : j + chunk_size]
            if aug_num > 0:
                ret2d = ch.squeeze(1)
                pert_list, norm_list = [], []
                for k in range(0, ret2d.size(0), mini_batch):
                    mini = ret2d[k : k + mini_batch]
                    for _ in range(aug_num):
                        ns = (
                            noise_fn(tuple(mini.shape), mini.device, mini.dtype)
                            if noise_fn is not None
                            else torch.randn_like(mini)
                        )
                        p = mini + ns @ P0_min
                        pert_list.append(p)
                        norm_list.append(torch.matmul(p, erase_w.T).norm(dim=1))
                po = torch.cat(pert_list, dim=0)
                pn = torch.cat(norm_list, dim=0)
                kept = po[pn > pn.mean()].unsqueeze(1)
                if kept.size(0) > 0:
                    ch = torch.cat([ch, kept], dim=0)
            valid_num += ch.shape[0]
            sum_ret_chunks.append((ch.transpose(1, 2) @ ch).sum(0))
        sum_ret = torch.stack(sum_ret_chunks, dim=0).sum(0) / max(valid_num, 1)

        U, S, _ = torch.linalg.svd(sum_ret, full_matrices=True)
        U_null = U[:, S < threshold]
        P = U_null @ U_null.T
        M = torch.inverse(sum_tt @ P + retain_scale * I)
        delta_W = (
            W
            @ (sum_at - sum_tt)
            @ P
            @ (I - M @ K2_d @ torch.inverse(K2_d.T @ P @ M @ K2_d + lamb * I2) @ K2_d.T @ P)
            @ M
        )
        out[f"unet.{name}.weight"] = W + delta_W
    return out
