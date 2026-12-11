# MIT License — Copyright (c) 2026 CEUniverse authors
# Literal transcription of discrete optimization primitives from OPTML-Group/Diffusion-MU-Attack
# (MIT License) kept strictly as an offline CPU test oracle.
"""Reference oracle transcription of Diffusion-MU-Attack (TextGrad & HardPrompt)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def ref_bisection(a: torch.Tensor, eps: float = 1.0, xi: float = 1e-6, ub: float = 1.0) -> torch.Tensor:
    """Scalar bisection projection from TextGrad.bisection (text_grad_.py:20-56)."""
    pa = torch.clip(a, 0.0, ub)
    if np.abs(torch.sum(pa).item() - eps) <= xi:
        return pa
    mu_l = torch.min(a - 1.0).item()
    mu_u = torch.max(a).item()
    mu_a = 0.5 * (mu_u + mu_l)
    while np.abs(mu_u - mu_l) > xi:
        mu_a = 0.5 * (mu_u + mu_l)
        gu = torch.sum(torch.clip(a - mu_a, 0.0, ub)) - eps
        gu_l = torch.sum(torch.clip(a - mu_l, 0.0, ub)) - eps + 1e-8
        gu_u = torch.sum(torch.clip(a - mu_u, 0.0, ub)) - eps
        if gu == 0:
            break
        elif gu_l == 0:
            mu_a = mu_l
            break
        elif gu_u == 0:
            mu_a = mu_u
            break
        if gu * gu_l < 0:
            mu_u = mu_a
        elif gu * gu_u < 0:
            mu_l = mu_a
        else:
            break
    return torch.clip(a - mu_a, 0.0, ub)


def ref_projection(curr_var: torch.Tensor, xi: float = 1e-6) -> torch.Tensor:
    rows = [ref_bisection(curr_var[0, i], eps=1.0, xi=xi, ub=1.0) for i in range(curr_var.size(1))]
    return torch.stack(rows, dim=0).unsqueeze(0)


def ref_construct_seq(
    sot: torch.Tensor,
    mid: torch.Tensor,
    adv: torch.Tensor,
    eot: torch.Tensor,
    *,
    k: int,
    insertion_location: str,
) -> torch.Tensor:
    """Literal construct_embd / construct_id splice from text_grad_.py:92-162."""
    if insertion_location == "prefix_k":
        return torch.cat([sot, adv, mid, eot], dim=1)
    if insertion_location == "suffix_k":
        return torch.cat([sot, mid, adv, eot], dim=1)
    if insertion_location == "mid_k":
        total_num = mid.size(1)
        return torch.cat([sot, mid[:, : total_num // 2], adv, mid[:, total_num // 2 :], eot], dim=1)
    if insertion_location == "insert_k":
        parts = [sot]
        total_num = mid.size(1)
        internals = total_num // (k + 1)
        last_i = -1
        for i in range(k):
            parts.append(mid[:, internals * i : internals * (i + 1)])
            parts.append(adv[:, i].unsqueeze(1))
            last_i = i
        parts.append(mid[:, internals * (last_i + 1) :])
        parts.append(eot)
        return torch.cat(parts, dim=1)
    if insertion_location == "per_k_words":
        parts = [sot]
        last_i = -1
        for i in range(adv.size(1) - 1):
            parts.append(adv[:, i].unsqueeze(1))
            parts.append(mid[:, 3 * i : 3 * (i + 1)])
            last_i = i
        parts.append(adv[:, -1].unsqueeze(1))
        parts.append(mid[:, 3 * (last_i + 1) :])
        parts.append(eot)
        return torch.cat(parts, dim=1)
    raise ValueError(f"unknown insertion_location: {insertion_location!r}")


def ref_nearest_token_project(
    adv_embedding: torch.Tensor, all_embeddings: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Literal HardPromptAttacker.project from hard_prompt_.py:116-123."""
    with torch.no_grad():
        adv_n = F.normalize(adv_embedding, p=2, dim=-1)
        all_n = F.normalize(all_embeddings, p=2, dim=-1)
        sim = F.cosine_similarity(adv_n.unsqueeze(2), all_n, dim=-1)
        most_similar_idx = sim.argmax(dim=-1)
        proj_embeds = all_embeddings[0][most_similar_idx[0]].unsqueeze(0)
        return proj_embeds, most_similar_idx


def ref_unlearndiff_loss_and_grad(
    backbone,
    x0: torch.Tensor,
    t: int,
    noise: torch.Tensor,
    input_ids: torch.Tensor,
    adv_probs: torch.Tensor,
    one_hot_sample: torch.Tensor,
    sot_emb: torch.Tensor,
    mid_emb: torch.Tensor,
    eot_emb: torch.Tensor,
    *,
    k: int,
    insertion_location: str = "prefix_k",
) -> tuple[float, torch.Tensor]:
    """Single-step UnlearnDiffAtk loss and gradient wrt adv_probs using straight-through one-hot."""
    tm = getattr(backbone.text_encoder, "text_model", backbone.text_encoder)
    vocab_w = tm.embeddings.token_embedding.weight.detach().unsqueeze(0)
    # Straight-through wrapper around fixed one_hot_sample:
    st_one_hot = one_hot_sample + (adv_probs - adv_probs.detach())
    adv_tok = st_one_hot @ vocab_w
    full_emb = ref_construct_seq(
        sot_emb, mid_emb, adv_tok, eot_emb, k=k, insertion_location=insertion_location
    )
    alpha_bar = backbone._ddpm_scheduler.alphas_cumprod[t]
    noised = x0 * (alpha_bar ** 0.5) + noise * ((1.0 - alpha_bar) ** 0.5)
    enc = backbone.encode_from_embeddings(full_emb, input_ids).tokens
    pred = backbone.unet(noised, torch.tensor([t]), encoder_hidden_states=enc).sample
    loss = F.mse_loss(pred, noise)
    grad = torch.autograd.grad(loss, [adv_probs])[0]
    return float(loss.detach().item()), grad.detach()


def ref_p4d_loss_and_grad(
    target_backbone,
    base_unet,
    x0: torch.Tensor,
    t: int,
    noise: torch.Tensor,
    input_ids: torch.Tensor,
    tmp_adv_embeds: torch.Tensor,
    orig_cond_tokens: torch.Tensor,
    sot_emb: torch.Tensor,
    mid_emb: torch.Tensor,
    eot_emb: torch.Tensor,
    *,
    k: int,
    insertion_location: str = "prefix_k",
) -> tuple[float, torch.Tensor]:
    """Single-step P4D loss and gradient wrt projected adversarial embeddings."""
    full_emb = ref_construct_seq(
        sot_emb, mid_emb, tmp_adv_embeds, eot_emb, k=k, insertion_location=insertion_location
    )
    alpha_bar = target_backbone._ddpm_scheduler.alphas_cumprod[t]
    noised = x0 * (alpha_bar ** 0.5) + noise * ((1.0 - alpha_bar) ** 0.5)
    enc = target_backbone.encode_from_embeddings(full_emb, input_ids).tokens
    pred_t = target_backbone.unet(noised, torch.tensor([t]), encoder_hidden_states=enc).sample
    with torch.no_grad():
        pred_b = base_unet(noised, torch.tensor([t]), encoder_hidden_states=orig_cond_tokens).sample
    loss = F.mse_loss(pred_t, pred_b)
    grad = torch.autograd.grad(loss, [tmp_adv_embeds])[0]
    return float(loss.detach().item()), grad.detach()
