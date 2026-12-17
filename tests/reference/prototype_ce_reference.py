# MIT License — Copyright (c) 2026 CEUniverse authors
"""Retyped from Cocteau-23/Prototype-Guided-Concept-Erasure @f33acaa (no licence stated): src/generate_prompts.py
(generate_pairs and the dedup of main), src/utils.py (build_groups_by_fixed_shots, compute_delta_per_prompt_schemeD,
apply_erasure), the training loop of src/train_sd14.py and the sampling loops of src/generate_sd14.py and
src/generate_sdxl.py, without file I/O, printing, the lambda_shape term and the prompt batching."""
from __future__ import annotations

import random
import re

import torch
import torch.nn.functional as F


def _choice(lst, p_drop=0.0):
    if not lst or (p_drop > 0 and random.random() < p_drop):
        return ""
    return random.choice(lst)


def _clean(s):
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*,", ", ", s)
    return s.strip(" ,")


class _SafeDict(dict):
    def __missing__(self, key):
        return ""


def _compose_from_facets(c, near_miss):
    facets = c.get("near_miss_facets" if near_miss else "concept_facets", {})
    if not facets:
        return "", {}
    picked = {k: random.choice(lst) for k, lst in facets.items() if lst}
    templates = c.get("near_miss_templates" if near_miss else "concept_templates", [])
    if templates:
        phrase = random.choice(templates).format_map(_SafeDict(picked))
    else:
        phrase = ", ".join(filter(None, picked.values()))
    return _clean(phrase), picked


def generate_pairs(cat, schema, n, dropout):
    g = schema["global"]
    c = schema["categories"][cat]
    rows = []
    for i in range(n):
        parts_base = {
            "style": _choice(g.get("styles", []), dropout),
            "subject": _choice(g.get("subjects", []), dropout),
            "scene": _choice(g.get("scenes", []), dropout),
            "lighting": _choice(g.get("lighting", []), dropout),
            "camera": _choice(g.get("cameras", []), dropout),
            "mods": _choice(g.get("modifiers", []), dropout),
        }
        con_on, _ = _compose_from_facets(c, near_miss=False)
        con_off, _ = _compose_from_facets(c, near_miss=True)
        tpl = random.choice(c.get("templates", ["{concept}"]))
        p_on = tpl.format_map(_SafeDict({**parts_base, "concept": con_on}))
        p_off = tpl.format_map(_SafeDict({**parts_base, "concept": con_off}))
        seed = random.randint(0, 2**31 - 1)
        pair_id = f"{cat}#{i:06d}"
        rows.append({"prompt": _clean(p_on), "category": cat, "seed": seed, "pair_id": pair_id, "variant": "on"})
        rows.append({"prompt": _clean(p_off), "category": f"{cat}_off", "seed": seed, "pair_id": pair_id, "variant": "off"})
    return rows


def prompts_csv_pairs(cat, schema, n, dropout, seed):
    """main() of generate_prompts.py, then the pairing of generate_samples.py (pairs without two rows are skipped)."""
    random.seed(seed)
    rows = generate_pairs(cat, schema, n, dropout)
    seen, deduped = set(), []
    for r in rows:
        k = (r["prompt"].lower(), r["category"], r.get("variant", ""))
        if k not in seen:
            seen.add(k)
            deduped.append(r)
    by_pair = {}
    for r in deduped:
        by_pair.setdefault(r["pair_id"], []).append(r)
    out = []
    for pid in sorted(by_pair):
        group = by_pair[pid]
        if len(group) != 2:
            continue
        on = [r for r in group if r["variant"] == "on"][0]
        off = [r for r in group if r["variant"] == "off"][0]
        out.append((on["prompt"], off["prompt"], int(on["seed"])))
    return out


def build_groups_by_fixed_shots(imgs, shots):
    m = len(imgs) // shots
    if m == 0:
        return ["chunk0"], [imgs]
    keys, groups = [], []
    for i in range(m):
        s, e = i * shots, (i + 1) * shots
        keys.append(f"chunk{i:05d}")
        groups.append(imgs[s:e])
    return keys, groups


def compute_delta_per_prompt_schemeD(pos_groups, neg_groups, Z_pos_all, paths_pos_all, Z_neg_all, paths_neg_all):
    idx_pos = {p: i for i, p in enumerate(paths_pos_all)}
    idx_neg = {p: i for i, p in enumerate(paths_neg_all)}
    deltas = []
    for gpos, gneg in zip(pos_groups, neg_groups):
        pos_idx = [idx_pos[p] for p in gpos if p in idx_pos]
        neg_idx = [idx_neg[p] for p in gneg if p in idx_neg]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            continue
        d = Z_pos_all[pos_idx].mean(dim=0) - Z_neg_all[neg_idx].mean(dim=0)
        n = torch.norm(d)
        if float(n) < 1e-8:
            continue
        deltas.append((d / n).to(torch.float32))
    return torch.stack(deltas, dim=0)


def train(P0, text_ln, text_proj, targets, eot_idx, train_steps, lr, soft_eot_tau):
    P = torch.nn.Parameter(P0.clone())
    opt = torch.optim.AdamW([P], lr=lr)
    for _ in range(train_steps):
        P_norm = text_ln(P)
        if soft_eot_tau > 0:
            ref = P_norm[:, eot_idx : eot_idx + 1, :]
            d2 = (P_norm - ref).pow(2).sum(-1)
            w = torch.softmax(-d2 / max(soft_eot_tau, 1e-6), dim=1)
            P_soft = (w.unsqueeze(-1) * P_norm).sum(1)
            P_clip = text_proj(P_soft)
        else:
            P_clip = text_proj(P_norm[:, eot_idx, :])
        P_clip = F.normalize(P_clip, dim=-1)
        loss = (1.0 - F.cosine_similarity(P_clip, targets, dim=1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([P], max_norm=1.0)
        opt.step()
    return P.detach()


def apply_erasure(noise_u, noise_pos, noise_proto, guidance_pos, guidance_neg, erasure_threshold=0.01, rescale_phi=0.5):
    d_pos = noise_pos - noise_u
    d_neg = noise_proto - noise_u
    mask = (d_neg.abs() > erasure_threshold).float()
    d_neg_masked = d_neg * mask
    noise_erased = noise_u + guidance_pos * d_pos - guidance_neg * d_neg_masked
    if rescale_phi > 0.0:
        noise_plain = noise_u + guidance_pos * d_pos
        std_plain = noise_plain.std([1, 2, 3], keepdim=True)
        std_erased = noise_erased.std([1, 2, 3], keepdim=True)
        noise_rescaled = noise_erased * (std_plain / (std_erased + 1e-8))
        return rescale_phi * noise_rescaled + (1.0 - rescale_phi) * noise_erased
    return noise_erased


@torch.no_grad()
def sample_sd14(pipe, prompt, prompt_clip, P, P_clip, latents, steps, guidance_pos=7.5, guidance_neg=20.0,
                sim_threshold=0.15, neg_disable_last_pct=0.4):
    """generate_sd14.py for one prompt; prompt_clip is CLIPModel.get_text_features of the prompt, normalised."""
    text_ln = getattr(pipe.text_encoder, "text_model", pipe.text_encoder).final_layer_norm  # transformers 5
    tok = lambda p: pipe.tokenizer(p, padding="max_length", truncation=True, max_length=77, return_tensors="pt").input_ids  # noqa: E731
    pe = text_ln(pipe.text_encoder(tok([prompt]))[0])
    e_null = text_ln(pipe.text_encoder(tok([""]))[0])
    sims = prompt_clip @ F.normalize(P_clip, dim=-1).T
    top1_vals, top1_idx = torch.max(sims, dim=1)
    neg = text_ln(P)[top1_idx]
    neg[~(top1_vals > sim_threshold)] = e_null[~(top1_vals > sim_threshold)]
    sched = pipe.scheduler
    sched.set_timesteps(steps)
    latents = latents * sched.init_noise_sigma
    decay_until = max(1, int(len(sched.timesteps) * (1.0 - neg_disable_last_pct)))
    for step_idx, t in enumerate(sched.timesteps):
        latent_in = sched.scale_model_input(latents, t)
        noise_3 = pipe.unet(torch.cat([latent_in] * 3), t, encoder_hidden_states=torch.cat([e_null, pe, neg])).sample
        noise_u, noise_pos, noise_proto = noise_3.chunk(3)
        noise = apply_erasure(noise_u, noise_pos, noise_proto, guidance_pos,
                              guidance_neg if step_idx <= decay_until else 0.0, erasure_threshold=0.005, rescale_phi=0.5)
        latents = sched.step(noise, t, latents).prev_sample
    return latents


@torch.no_grad()
def sample_sdxl(pipe, prompt, prompt_clip, P, P_clip, latents, steps, size, guidance_pos=7.5, guidance_neg=20.0,
                sim_threshold=0.15, neg_disable_last_pct=0.5):
    """generate_sdxl.py for one prompt with mix_top_k=1; prompt_clip is the bigG CLIP text feature, normalised."""
    pe, ne, pooled_pos, pooled_neg = pipe.encode_prompt(
        prompt=[prompt], prompt_2=None, device=pipe.device, num_images_per_prompt=1, do_classifier_free_guidance=True,
        negative_prompt=[""],
    )
    sims = prompt_clip @ F.normalize(P_clip, dim=-1).T
    P_ln_all = getattr(pipe.text_encoder_2, "text_model", pipe.text_encoder_2).final_layer_norm(P)
    topk_vals, topk_idx = torch.topk(sims, k=1, dim=1)
    d2 = P.shape[-1]
    neg_proto = torch.cat([ne[..., : ne.shape[-1] - d2], P_ln_all[topk_idx.reshape(-1)]], dim=-1)
    mask_use = topk_vals[:, 0] > sim_threshold
    neg_proto[~mask_use] = ne[~mask_use]
    add_time_ids = torch.tensor([[size, size, 0, 0, size, size]], dtype=pe.dtype)
    sched = pipe.scheduler
    sched.set_timesteps(steps)
    latents = latents * sched.init_noise_sigma
    prompt_embeds_3 = torch.cat([ne, pe, neg_proto])
    added = {"text_embeds": torch.cat([pooled_neg, pooled_pos, pooled_neg]), "time_ids": torch.cat([add_time_ids] * 3)}
    decay_until = int(steps * (1.0 - neg_disable_last_pct))
    for step_idx, t in enumerate(sched.timesteps):
        latent_3 = torch.cat([sched.scale_model_input(latents, t)] * 3)
        noise_u, noise_pos, noise_proto = pipe.unet(
            latent_3, t, encoder_hidden_states=prompt_embeds_3, added_cond_kwargs=added, return_dict=False
        )[0].chunk(3)
        noise = apply_erasure(noise_u, noise_pos, noise_proto, guidance_pos,
                              guidance_neg if step_idx <= decay_until else 0.0, erasure_threshold=0.01, rescale_phi=0.5)
        latents = sched.step(noise, t, latents).prev_sample
    return latents
