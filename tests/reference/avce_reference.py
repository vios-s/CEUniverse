# MIT License — Copyright (c) 2026 CEUniverse authors
"""Retyped from kaiyuan02415/AVCE @972689c (MIT), avce/train_avce.py: _compute_entropy_factor,
_compute_mi_softmask_emptyneg, mus_edit_stage (svd=False; ``pipe`` replaced by a UNet and an ``encode`` callable that
returns ``(prompt_embeds, attention_mask)`` like ``get_embeddings``), pcgrad_merge, weighted_sample_without_replacement
and run_paia_attack (latent shape and UNet conditioning passed in). Prints and GC calls dropped."""
from __future__ import annotations

import random

import numpy as np
import torch


def _compute_entropy_factor(W_old, concept_vecs, num_samples=20, bins=20, noise_sigma=0.01, eps=1e-8):
    out_dim, _ = W_old.shape
    dtype = W_old.dtype
    device = W_old.device
    acts = []
    for c in concept_vecs:
        c = c.to(device=device, dtype=dtype)
        for _ in range(num_samples):
            noise = torch.randn_like(c, dtype=dtype, device=device) * noise_sigma
            acts.append((W_old @ (c + noise)).unsqueeze(1))
    acts = torch.cat(acts, dim=1)
    acts = torch.nan_to_num(acts, nan=0.0)
    min_v = acts.min(dim=1, keepdim=True).values
    max_v = acts.max(dim=1, keepdim=True).values
    acts = (acts - min_v) / (max_v - min_v + eps)
    e = torch.zeros(out_dim, device=device, dtype=dtype)
    logK = torch.log(torch.tensor(float(bins), device=device))
    acts_f32 = acts.float()
    for i in range(out_dim):
        hist = torch.histc(acts_f32[i], bins=bins, min=0.0, max=1.0)
        p = hist / (hist.sum() + eps)
        H = -(p * (p + eps).log()).sum()
        e[i] = 1 - H / logK
    return e.to(dtype)


def _compute_mi_softmask_emptyneg(W_old, c_vec, empty_vec, num_pos=5, T=0.7, p=2.0, noise_sigma=0.05, eps=1e-8):
    device = W_old.device
    dtype = W_old.dtype
    out_dim, _ = W_old.shape
    c_vec = c_vec.to(device=device, dtype=dtype)
    empty_vec = empty_vec.to(device=device, dtype=dtype)
    pos = c_vec.repeat(num_pos, 1) + noise_sigma * torch.randn(num_pos, c_vec.numel(), device=device, dtype=dtype)
    neg = empty_vec.repeat(num_pos, 1) + noise_sigma * torch.randn(num_pos, c_vec.numel(), device=device, dtype=dtype)
    samples = torch.cat([pos, neg], dim=0)
    labels = torch.cat([torch.ones(num_pos, device=device), torch.zeros(num_pos, device=device)])
    acts = W_old @ samples.t()
    tau = acts.median(dim=1, keepdim=True).values
    Z = (acts > tau).long()
    K = 2 * num_pos
    mi = torch.zeros(out_dim, device=device, dtype=dtype)
    for i in range(out_dim):
        z = Z[i]
        n11 = ((z == 1) & (labels == 1)).sum().to(dtype) + eps
        n10 = ((z == 1) & (labels == 0)).sum().to(dtype) + eps
        n01 = ((z == 0) & (labels == 1)).sum().to(dtype) + eps
        n00 = ((z == 0) & (labels == 0)).sum().to(dtype) + eps
        p11, p10, p01, p00 = n11 / K, n10 / K, n01 / K, n00 / K
        p1_, p0_ = p11 + p10, p01 + p00
        p_1, p_0 = p11 + p01, p10 + p00
        mi[i] = (p11 * torch.log(p11 / (p1_ * p_1)) + p10 * torch.log(p10 / (p1_ * p_0))
                 + p01 * torch.log(p01 / (p0_ * p_1)) + p00 * torch.log(p00 / (p0_ * p_0)))
    mi_std = (mi - mi.mean()) / (mi.std() + eps)
    m = torch.sigmoid(mi_std / T).pow(p)
    return m.view(-1, 1)


@torch.no_grad()
def mus_edit_stage(unet, encode, concepts_list, concept_type='object', technique='tensor', p=2.0, erase_scale=1.0,
                   alpha_min=0.1, entropy_samples=20, entropy_bins=20, noise_sigma=0.01, lamb=0.5):
    old_texts = []
    if concept_type == 'art':
        additional_prompts = ['painting by {c}', 'art by {c}', 'artwork by {c}', 'picture by {c}', 'style of {c}']
    else:
        additional_prompts = ['image of {c}', 'photo of {c}', 'portrait of {c}', 'picture of {c}', 'painting of {c}']
    for c in concepts_list:
        old_texts.append(f'{c}')
        for prompt in additional_prompts:
            old_texts.append(prompt.format(c=c))
    new_texts = [' ' for _ in old_texts]
    ca_layers = [m for n, m in unet.named_modules() if 'attn2' in n and m.__class__.__name__ == 'Attention']
    embeds_all, attention_mask_all = encode(old_texts)
    concept_vecs = [emb[mask.sum() - 2] for emb, mask in zip(embeds_all, attention_mask_all)]
    blank_emb, _ = encode([""])
    empty_vec = blank_emb[0, 1, :].detach()
    C_full = torch.stack(concept_vecs, 1)
    CCt = C_full @ C_full.t()
    for matrix_type in ['to_v', 'to_k']:
        for ca in ca_layers:
            module = getattr(ca, matrix_type)
            W_old = module.weight.data.clone()
            dtype = W_old.dtype
            out_dim, in_dim = W_old.shape
            mat1 = lamb * W_old.clone()
            mat2 = lamb * torch.eye(in_dim, dtype=dtype) + CCt.to(dtype=dtype)
            for ot, nt, c_vec in zip(old_texts, new_texts, concept_vecs):
                emb_pair, mask_pair = encode([ot, nt])
                f_o = mask_pair[0].sum().item() - 2
                f_n = mask_pair[1].sum().item() - 2
                far = max(f_o, f_n)
                old_emb = emb_pair[0][f_o: len(emb_pair[0]) - max(0, far - f_o)]
                new_emb = emb_pair[1][f_n: len(emb_pair[1]) - max(0, far - f_n)]
                context = old_emb.detach()
                if technique == 'tensor':
                    u = module(context).detach(); u = u / u.norm()
                    v = module(new_emb).detach()
                    vals_curr = (v - (u * v).sum() * u).detach()
                else:
                    vals_curr = module(new_emb).detach()
                ctx_v = context.view(context.size(0), context.size(1), 1)
                ctx_vT = context.view(context.size(0), 1, context.size(1))
                val_v = vals_curr.view(vals_curr.size(0), vals_curr.size(1), 1)
                for_mat1 = (val_v @ ctx_vT).sum(0)
                for_mat2 = (ctx_v @ ctx_vT).sum(0)
                row_w = _compute_mi_softmask_emptyneg(W_old, c_vec, empty_vec, p=p, noise_sigma=noise_sigma)
                mat1 += erase_scale * (for_mat1.to(dtype) * row_w.to(dtype))
                mat2 += erase_scale * for_mat2.to(dtype)
            mat2_inv = torch.inverse(mat2.float().cpu())
            W_new = mat1.float() @ mat2_inv.float()
            W_new = torch.nan_to_num(W_new, nan=0.0, posinf=60000.0, neginf=-60000.0).to(dtype)
            e_i = _compute_entropy_factor(W_old, concept_vecs, num_samples=entropy_samples, bins=entropy_bins,
                                          noise_sigma=noise_sigma)
            alpha = alpha_min + (1 - alpha_min) * e_i
            alpha = torch.nan_to_num(alpha, nan=1.0)
            W_final = alpha.view(-1, 1) * W_new + (1 - alpha).view(-1, 1) * W_old
            W_final = torch.nan_to_num(W_final, nan=0.0)
            module.weight.data.copy_(W_final)


def pcgrad_merge(losses, params, eps=1e-12, weights=None):
    task_grads = []
    for L in losses:
        g = torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)
        task_grads.append(list(g))
    K = len(task_grads); proj_grads = []
    for i in range(K):
        gi = [t.clone() if t is not None else None for t in task_grads[i]]
        order = torch.randperm(K).tolist()
        for j in order:
            if j == i: continue
            gj = task_grads[j]
            dot = 0; denom = 0
            for a, b in zip(gi, gj):
                if a is not None and b is not None:
                    dot += (a * b).sum(); denom += (b * b).sum()
            if dot < 0:
                coeff = dot / (denom + eps)
                for k in range(len(gi)):
                    if gi[k] is not None and gj[k] is not None: gi[k] -= coeff * gj[k]
        proj_grads.append(gi)
    if weights is None: weights = [1.0] * K
    merged = []
    for p_idx in range(len(params)):
        valid = []; valid_w = []
        for i in range(K):
            if proj_grads[i][p_idx] is not None:
                valid.append(proj_grads[i][p_idx])
                valid_w.append(weights[i])
        if not valid: merged.append(None)
        else:
            ws = sum(valid_w)
            if ws <= 0: merged.append(sum(valid) / len(valid))
            else:
                out = valid[0] * valid_w[0]
                for gg, ww in zip(valid[1:], valid_w[1:]): out += gg * ww
                merged.append(out / ws)
    return merged


def weighted_sample_without_replacement(items, k, probs):
    n = len(items)
    if k <= 0: return []
    k = min(k, n)
    p = np.asarray(probs, dtype=np.float64); p = np.clip(p, 0.0, None)
    s = p.sum()
    if s <= 0: return random.sample(items, k=k)
    p = p / s
    idx = np.random.choice(np.arange(n), size=k, replace=False, p=p)
    return [items[i] for i in idx.tolist()]


def hcm_probs(concepts, ema_loss, HCM_TAU=0.7, HCM_UNIFORM_MIX=0.2):
    """The HCM sampling probabilities of the training loop."""
    hardness = np.array([(ema_loss[c] + 1e-3) ** HCM_TAU for c in concepts], dtype=np.float64)
    hard_p = hardness / (hardness.sum() + 1e-12)
    uni_p = np.ones_like(hard_p) / len(hard_p)
    return (1.0 - HCM_UNIFORM_MIX) * hard_p + HCM_UNIFORM_MIX * uni_p


def run_paia_attack(timesteps, base_unet, student_unet, original_embeds, cond_kwargs, shape, num_steps=5, lr=1e-2):
    adv_embeds = original_embeds.detach().clone().requires_grad_(True)
    optimizer_attack = torch.optim.Adam([adv_embeds], lr=lr)
    student_unet.eval(); base_unet.eval()
    for _ in range(num_steps):
        optimizer_attack.zero_grad()
        t_idx = torch.randint(400, 800, (1,)).item()
        t_idx = min(t_idx, len(timesteps) - 1)
        t = timesteps[t_idx].unsqueeze(0)
        latents = torch.randn(shape, dtype=original_embeds.dtype)
        with torch.no_grad():
            noise_base = base_unet(latents, t, encoder_hidden_states=adv_embeds, **cond_kwargs).sample
        noise_student = student_unet(latents, t, encoder_hidden_states=adv_embeds, **cond_kwargs).sample
        loss = torch.nn.functional.mse_loss(noise_student, noise_base)
        loss.backward()
        optimizer_attack.step()
    student_unet.train()
    return adv_embeds.detach()
