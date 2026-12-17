# MIT License — Copyright (c) 2026 CEUniverse authors
"""The authors' own functions, extracted from github.com/xszz666/TokenErase @53ad396 for use as a test oracle.

Upstream states no licence; permission from the authors is pending. Debug prints, dead branches and the options the
released command does not use are cut; the rest is upstream's code. ``train`` is the loop of ``train.py:907-1234``.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ref_util/mrsa_integrated.py:7-166
class MultiReferenceSelfAttention:
    def __init__(self, start_step=0, end_step=50, layer_idx=None, ref_masks=None, mask_weights=(1.0,), style_fidelity=1):
        self.cur_step = 0
        self.num_att_layers = -1
        self.cur_att_layer = 0
        self.step_idx = list(range(start_step, end_step))
        self.layer_idx = layer_idx
        self.ref_masks = ref_masks
        self.mask_weights = mask_weights
        self.style_fidelity = style_fidelity
        self.enabled = False
        self.use_reference = False

    def __call__(self, q, k, v, sim, attn, is_cross, num_heads, **kwargs):
        if not self.enabled or not self.use_reference or is_cross:
            out = self.sa_forward(q, k, v, sim, attn, num_heads)
        else:
            out = self.mrsa_forward(q, k, v, sim, attn, is_cross, num_heads, **kwargs)
        if self.enabled:
            self.cur_att_layer += 1
            if self.cur_att_layer == self.num_att_layers:
                self.cur_att_layer = 0
                self.cur_step += 1
        return out

    def get_ref_mask(self, ref_mask, mask_weight, H, W):
        ref_mask = ref_mask.float() * mask_weight
        ref_mask = F.interpolate(ref_mask, (H, W))
        return ref_mask.flatten()

    def attn_batch(self, q, k, v, num_heads, **kwargs):
        B = q.shape[0] // num_heads
        H = W = int(np.sqrt(q.shape[1]))
        q = rearrange(q, "(b h) n d -> h (b n) d", h=num_heads)
        k = rearrange(k, "(b h) n d -> h (b n) d", h=num_heads)
        v = rearrange(v, "(b h) n d -> h (b n) d", h=num_heads)
        sim = torch.einsum("h i d, h j d -> h i j", q, k) * kwargs.get("scale")
        if kwargs.get("attn_batch_type") == "mrsa":
            sim_own, sim_refs = sim[..., : H * W], sim[..., H * W :]
            sim_or = [sim_own]
            for i, (ref_mask, mask_weight) in enumerate(zip(self.ref_masks, self.mask_weights)):
                ref_mask = self.get_ref_mask(ref_mask, mask_weight, H, W)
                sim_ref = sim_refs[..., H * W * i : H * W * (i + 1)]
                sim_ref = sim_ref + ref_mask.masked_fill(ref_mask == 0, torch.finfo(sim.dtype).min)
                sim_or.append(sim_ref)
            sim = torch.cat(sim_or, dim=-1)
        attn = sim.softmax(-1)
        if len(attn) == 2 * len(v):
            v = torch.cat([v] * 2)
        out = torch.einsum("h i j, h j d -> h i d", attn, v)
        return rearrange(out, "(h1 h) (b n) d -> (h1 b) n (h d)", b=B, h=num_heads)

    def sa_forward(self, q, k, v, sim, attn, num_heads):
        out = torch.einsum("b i j, b j d -> b i d", attn, v)
        return rearrange(out, "(b h) n d -> b n (h d)", h=num_heads)

    def mrsa_forward(self, q, k, v, sim, attn, is_cross, num_heads, **kwargs):
        if is_cross or self.cur_step not in self.step_idx or self.cur_att_layer // 2 not in self.layer_idx:
            return self.sa_forward(q, k, v, sim, attn, num_heads)
        B = q.shape[0] // num_heads // 2
        if B <= 1:
            return self.sa_forward(q, k, v, sim, attn, num_heads)
        qu, qc = q.chunk(2)
        ku, kc = k.chunk(2)
        vu, vc = v.chunk(2)
        qu_o, qc_o = qu[:num_heads], qc[:num_heads]
        ku_o, ku_r = ku[:num_heads], ku[num_heads:]
        kc_o, kc_r = kc[:num_heads], kc[num_heads:]
        vu_o, vu_r = vu[:num_heads], vu[num_heads:]
        vc_o, vc_r = vc[:num_heads], vc[num_heads:]
        ku_cat, vu_cat = torch.cat([ku_o, *ku_r.chunk(B - 1)], 1), torch.cat([vu_o, *vu_r.chunk(B - 1)], 1)
        kc_cat, vc_cat = torch.cat([kc_o, *kc_r.chunk(B - 1)], 1), torch.cat([vc_o, *vc_r.chunk(B - 1)], 1)
        out_u_target = self.attn_batch(qu_o, ku_cat, vu_cat, num_heads, attn_batch_type="mrsa", **kwargs)
        out_c_target = self.attn_batch(qc_o, kc_cat, vc_cat, num_heads, attn_batch_type="mrsa", **kwargs)
        if self.style_fidelity > 0:
            own = self.attn_batch(qu_o, ku_o, vu_o, num_heads, **kwargs)
            out_u_target = (1 - self.style_fidelity) * out_u_target + self.style_fidelity * own
        out = self.sa_forward(q, k, v, sim, attn, num_heads)
        out_u, out_c = out.chunk(2)
        return torch.cat([out_u_target, out_u[1:], out_c_target, out_c[1:]], dim=0)


# ref_util/hack_attention_integrated.py:10-78
def hack_self_attention_to_mrsa(model, mrsa):
    def mrsa_forward(self):
        def forward(x, encoder_hidden_states=None, attention_mask=None, context=None, **kwargs):
            if encoder_hidden_states is not None:
                context = encoder_hidden_states
            to_out = self.to_out[0] if isinstance(self.to_out, nn.modules.container.ModuleList) else self.to_out
            h = self.heads
            q = self.to_q(x)
            is_cross = context is not None
            context = context if is_cross else x
            k = self.to_k(context)
            v = self.to_v(context)
            q, k, v = map(lambda t: rearrange(t, "b n (h d) -> (b h) n d", h=h), (q, k, v))
            sim = torch.einsum("b i d, b j d -> b i j", q, k) * self.scale
            attn = sim.softmax(dim=-1)
            return to_out(mrsa(q, k, v, sim, attn, is_cross, self.heads, scale=self.scale, **kwargs))

        return forward

    def hack_attention_module(net, count):
        for _name, subnet in net.named_children():
            if net.__class__.__name__ == "Attention":
                net.forward = mrsa_forward(net)
                return count + 1
            elif hasattr(net, "children"):
                count = hack_attention_module(subnet, count)
        return count

    cross_att_count = 0
    for net_name, net in model.named_children():
        if "down" in net_name or "mid" in net_name or "up" in net_name:
            cross_att_count += hack_attention_module(net, 0)
    mrsa.num_att_layers = cross_att_count


# textsliders/train_util.py:68-113
def text_tokenize(tokenizer, prompts):
    return tokenizer(
        prompts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt"
    ).input_ids


def encode_prompts(tokenizer, text_encoder, prompts):
    return text_encoder(text_tokenize(tokenizer, prompts))[0]


def encode_prompts_slider(tokenizer, text_encoder, prompts, sc=1.0):
    text_tokens = text_tokenize(tokenizer, prompts)
    idx = text_tokens.argmax(-1)
    text_embeddings = text_encoder(text_tokens)[0].clone()
    batch_indices = torch.arange(len(text_tokens))
    text_embeddings[batch_indices, idx, :] = sc * text_embeddings[batch_indices, idx, :]
    return text_embeddings


# textsliders/train_util.py:209-288
def predict_noise_with_reference(unet, scheduler, timestep, latents, text_embeddings, ref=None, guidance_scale=7.5):
    combined_latents = latents if ref is None else torch.cat([latents, ref], dim=0)
    latent_model_input = scheduler.scale_model_input(torch.cat([combined_latents] * 2), timestep)
    noise_pred = unet(latent_model_input, timestep, encoder_hidden_states=text_embeddings).sample
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    return (noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond))[:1]


# textsliders/train_util.py:316-385
@torch.no_grad()
def diffusion_with_reference(unet, scheduler, latents, text_embeddings, ref_latents_z_0, total_timesteps, guidance_scale):
    for timestep in scheduler.timesteps[0:total_timesteps]:
        ref_latents_noisy = None
        if ref_latents_z_0 is not None:
            noise = torch.randn_like(ref_latents_z_0)
            ref_latents_noisy = scheduler.add_noise(ref_latents_z_0, noise, timestep)
        noise_pred = predict_noise_with_reference(
            unet, scheduler, timestep, latents, text_embeddings, ref_latents_noisy, guidance_scale
        )
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample
    return latents


def train(
    tokenizer, text_encoder, unet, noise_scheduler, settings, initializer_token, ref_latents, *,
    max_train_steps, text_train_steps, lr, layer_idx, reset_counter, size, seed,
):  # fmt: skip
    """``reset_counter`` restarts the MRSA step counter every iteration, which upstream does not do.

    The draws that pick one of one prompt (pair, reference prompt) are left out, so the random stream is ours.
    """
    tokenizer.add_tokens(["<concept-lora>"])
    init_id = tokenizer.encode(initializer_token, add_special_tokens=False)[0]
    new_id = tokenizer.convert_tokens_to_ids("<concept-lora>")
    text_encoder.resize_token_embeddings(len(tokenizer))
    weight = text_encoder.get_input_embeddings().weight
    weight.data[new_id] = weight.data[init_id].clone()
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)
    weight.requires_grad_(True)
    optimizer = torch.optim.AdamW([weight], lr=lr, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    with torch.no_grad():
        cache = {p: encode_prompts(tokenizer, text_encoder, [p]) for k, p in settings.items() if k != "guidance_scale"}
    target, neutral, unconditional = settings["target"], settings["neutral"], settings["unconditional"]
    mrsa = MultiReferenceSelfAttention(0, 50, layer_idx, style_fidelity=1.0)
    hack_self_attention_to_mrsa(unet, mrsa)
    mrsa.enabled = True
    orig_embeds_params = weight.data.clone()

    random.seed(seed)
    torch.manual_seed(seed)
    for global_step in range(max_train_steps):
        if reset_counter:
            mrsa.cur_step = 0
        use_reference = global_step >= text_train_steps
        current_ref = None
        if use_reference:
            current_ref = ref_latents[random.randint(0, len(ref_latents) - 1)]
            mrsa.ref_masks = [torch.ones((1, 1, *current_ref.shape[2:]))]
        mrsa.use_reference = use_reference
        with torch.no_grad():
            noise_scheduler.set_timesteps(50)
            sc = float(random.choice([idx for idx in range(3)]))
            timesteps_to = torch.randint(1, 50, (1,)).item()
            latents = torch.randn((1, 4, size, size)) * noise_scheduler.init_noise_sigma
            prompts = [encode_prompts_slider(tokenizer, text_encoder, [target + ", <concept-lora>"], sc=sc)]
            positives, unconds = [cache[target]], [cache[unconditional]]
            if use_reference:
                prompts.append(cache[target])
                positives.append(cache[target])
                unconds.append(cache[unconditional])
            denoised = diffusion_with_reference(
                unet, noise_scheduler, latents, torch.cat(unconds + prompts), current_ref, timesteps_to, 3
            )
            noise_scheduler.set_timesteps(1000)
            t = noise_scheduler.timesteps[int(timesteps_to * 1000 / 50)]
            positive_latents = predict_noise_with_reference(
                unet, noise_scheduler, t, denoised, torch.cat(unconds + positives), current_ref, 1
            )
            mrsa.use_reference = False
            neutral_latents, unconditional_latents = (
                predict_noise_with_reference(
                    unet, noise_scheduler, t, denoised, torch.cat([cache[unconditional], cache[p]]), None, 1
                )
                for p in (neutral, unconditional)
            )
        grads = [encode_prompts_slider(tokenizer, text_encoder, [target + ", <concept-lora>"], sc=sc)] + prompts[1:]
        mrsa.use_reference = use_reference
        target_latents = predict_noise_with_reference(
            unet, noise_scheduler, t, denoised, torch.cat(unconds + grads), current_ref, 1
        )
        # textsliders/prompt_util.py:115-128
        loss = torch.nn.MSELoss()(
            target_latents,
            neutral_latents - sc * settings["guidance_scale"] * (positive_latents - unconditional_latents),
        )
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        with torch.no_grad():
            keep = torch.ones(len(weight), dtype=torch.bool)
            keep[new_id] = False
            weight[keep] = orig_embeds_params[keep]
    return weight.data[new_id].clone(), mrsa
