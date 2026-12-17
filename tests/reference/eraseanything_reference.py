# MIT License — Copyright (c) 2026 CEUniverse authors
"""Test oracle: functions retyped from tomguluson92/EraseAnything @67d8c0b (BSD-3-Clause), with the upstream structure.

Only device moves, logging and dead branches are left out. ``reference_training`` draws its random numbers in the order
of our trainer, so that both can be compared weight by weight.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from diffusers.models.embeddings import apply_rotary_emb


class FluxAttnProcessorWithMaps:
    """x/attention_processor.py: FluxAttnProcessor2_0 with sam_scaled_dot_product_attention (vis_attn = True)."""

    def __init__(self):
        self.attn_maps = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        batch_size = encoder_hidden_states.shape[0]
        query, key, value = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        head_dim = key.shape[-1] // attn.heads

        def split(x):
            return x.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        query, key, value = attn.norm_q(split(query)), attn.norm_k(split(key)), split(value)
        query = torch.cat([attn.norm_added_q(split(attn.add_q_proj(encoder_hidden_states))), query], dim=2)
        key = torch.cat([attn.norm_added_k(split(attn.add_k_proj(encoder_hidden_states))), key], dim=2)
        value = torch.cat([split(attn.add_v_proj(encoder_hidden_states)), value], dim=2)
        query = apply_rotary_emb(query, image_rotary_emb)
        key = apply_rotary_emb(key, image_rotary_emb)

        attn_weight = query @ key.transpose(-2, -1) * (1 / math.sqrt(query.size(-1)))
        attn_weight = torch.softmax(attn_weight, dim=-1)
        self.attn_maps = attn_weight
        hidden_states = (attn_weight @ value).transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        n = encoder_hidden_states.shape[1]
        encoder_hidden_states, hidden_states = hidden_states[:, :n], hidden_states[:, n:]
        return attn.to_out[1](attn.to_out[0](hidden_states)), attn.to_add_out(encoder_hidden_states)


class CustomFlowMatchEulerDiscreteScheduler(FlowMatchEulerDiscreteScheduler):
    """scheduler_process.py"""

    def set_train_timesteps(self, num_timesteps, device):
        t = torch.sigmoid(torch.randn((num_timesteps,), device=device))
        timesteps, _ = torch.sort(t * 1000, descending=True)  # upstream: (1 - t) * 1000, the same distribution
        self.timesteps = timesteps.to(device=device)

    def add_noise(self, original_samples, noise, timesteps):
        t_01 = timesteps / 1000
        return (1 - t_01) * original_samples + t_01 * noise


def search_sequence_numpy(arr, seq):
    """utils/find_token.py"""
    result_indices = []
    for row, col in zip(*np.where(seq != 0)):
        match_indices = np.where(arr[row] == seq[row, col])[0]
        if match_indices.size > 0:
            result_indices.extend([col_idx for col_idx in match_indices])
    return result_indices


def get_word_index(prompt, attn_words, tokenizer_t5, max_length=256):
    """utils/find_token.py"""
    def ids(text):
        return np.array(tokenizer_t5(text, padding="max_length", max_length=max_length, truncation=True).input_ids)[None]

    return search_sequence_numpy(ids(prompt), ids(attn_words))[:-1]


def calculate_steer_loss(unlearn_attn, neg_attn, irr_attn_lst, temperature=0.07):
    """utils/infoNCE.py"""
    unlearn_attn = unlearn_attn.mean(1).unsqueeze(1)
    neg_attn = neg_attn.mean(1).unsqueeze(1)
    irr_attn = torch.cat([item.mean(1).unsqueeze(1) for item in irr_attn_lst], dim=1)
    pn_embeds_normalized = F.normalize(torch.cat([unlearn_attn, irr_attn], dim=1), p=2, dim=2)
    neg_attn_normalized = F.normalize(neg_attn, p=2, dim=2)
    logits = torch.einsum("bnc,bmc->bnm", [neg_attn_normalized, pn_embeds_normalized])
    logits /= temperature
    nominator = torch.logsumexp(logits[:, :, : neg_attn.shape[1]], dim=(1, 2))
    denominator = torch.logsumexp(logits, dim=(1, 2))
    return torch.mean(nominator - denominator)


def attention_loss(attn_maps, remove_indices):
    """utils/calc_loss.py:430-441"""
    attn_map_mask = torch.ones_like(attn_maps)
    attn_map_mask[..., remove_indices] = 0
    attn_map_mask = 1 - attn_map_mask
    return sum(torch.norm(attn_map_mask * attn_maps, dim=(0, 1))).sum()


def steer_features(center, neg, pos_lst, remove_indices):
    """utils/calc_loss.py:596-606"""
    def info(m):
        return m[..., remove_indices][:, 0, ...].permute(0, 2, 1)

    return info(center), info(neg), [info(m) for m in pos_lst]


def reference_training(
    backbone, peft_tr, *, posterior, prompt, neg_prompt, key_word, synonym, irrelevant, steps, seed_rng, frozen, lr=1e-3
):
    """train_flux_lora.py:378-411 with calculate_upper_loss / calculate_lower_loss, for one image."""
    processor = FluxAttnProcessorWithMaps()
    backbone.transformer = peft_tr
    peft_tr.get_base_model().transformer_blocks[-1].attn.set_processor(processor)
    rng: random.Random = seed_rng
    noise_scheduler = CustomFlowMatchEulerDiscreteScheduler.from_config(backbone.scheduler.config)
    shape, img_ids = backbone.default_packed_latent_shape(1)
    optimizer = torch.optim.AdamW(
        [p for p in peft_tr.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.999), weight_decay=1e-5, eps=1e-8
    )

    def transformer(x, t, text, guidance):
        c = backbone.encode([text])
        out = peft_tr(
            hidden_states=x, timestep=t / 1000, guidance=torch.full((1,), float(guidance)), pooled_projections=c.pooled,
            encoder_hidden_states=c.tokens, txt_ids=c.extras["txt_ids"], img_ids=img_ids, return_dict=False,
        )[0]
        return out, processor.attn_maps

    @torch.no_grad()
    def latent_sample(scheduler, text, latents):
        scheduler.set_train_timesteps(28, device="cpu")
        attn_map_lst = []
        for t in scheduler.timesteps:
            noise_pred, attn_maps = transformer(latents, t.expand(1), text, 3)
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            attn_map_lst.append(attn_maps)
        return latents, attn_map_lst

    for global_step in range(steps):
        scheduler = copy.deepcopy(noise_scheduler)
        rng.sample(range(1), 1)
        model_input = (posterior.sample() - backbone.vae.config.shift_factor) * backbone.vae.config.scaling_factor
        model_input = FluxPipeline._pack_latents(model_input, *model_input.shape)
        text = prompt
        if rng.random() >= 0.1:
            tmp_words = text.split(" ")
            rng.shuffle(tmp_words)
            text = " ".join(tmp_words)
        rng.choice([synonym])
        remove_indices = get_word_index(text, key_word, backbone.tokenizer_2, backbone.max_sequence_length)
        if rng.random() >= 0.5:
            text = text.replace(key_word, synonym)

        if global_step % 2 == 0:
            t_enc_ddpm = torch.randint(1000, (1,))
            z, _ = latent_sample(scheduler, text, torch.randn(shape))
            with torch.no_grad():
                if frozen:
                    peft_tr.base_model.disable_adapter_layers()
                e_0, _ = transformer(z, t_enc_ddpm, neg_prompt, 3)
                e_p, _ = transformer(z, t_enc_ddpm, text, 3)
                if frozen:
                    peft_tr.base_model.enable_adapter_layers()
            e_n, _ = transformer(z, t_enc_ddpm, text, 3)
            loss_esd = torch.nn.MSELoss()(e_n, e_0 - (1 * (e_p - e_0)))
            noisy = scheduler.add_noise(model_input, torch.randn(shape), t_enc_ddpm)
            _, attn_maps = transformer(noisy, t_enc_ddpm, text, 3.5)
            loss = 1 * loss_esd + 0.001 * attention_loss(attn_maps, remove_indices)
        else:
            start_code = torch.randn(shape)
            attn_map_rand_idx = rng.randrange(28)
            _, attn_map_lst_neg = latent_sample(scheduler, synonym, start_code)
            pos_lst = [latent_sample(scheduler, c, start_code)[1][attn_map_rand_idx] for c in irrelevant]
            noise = torch.randn(shape)
            noisy = scheduler.add_noise(model_input, noise, t_enc_ddpm)
            model_pred, attn_maps = transformer(noisy, t_enc_ddpm, text, 3.5)
            loss_lora = torch.mean(((model_pred.float() - (noise - model_input).float()) ** 2).reshape(1, -1), 1)[0]
            center, neg, pos = steer_features(attn_maps, attn_map_lst_neg[attn_map_rand_idx], pos_lst, remove_indices)
            loss = 0.1 * loss_lora + 0.1 * calculate_steer_loss(center, neg, pos)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
