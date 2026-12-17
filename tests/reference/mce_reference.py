# MIT License — Copyright (c) 2026 CEUniverse authors
"""The authors' MCE functions, retyped from YaNgZhAnG-V5/minimalist_concept_erasure @ d178324 (no licence stated,
permission pending). Trimmed only where a branch is not reached with configs/flux.yaml."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps


def hard_concrete_distribution(p, beta=0.83, eps=1e-8, eta=1.1, gamma=-0.1):
    """src/diffsolver/utils/utils.py:213-223 (use_log False)."""
    u = torch.rand(p.shape).to(p.device)
    s = torch.sigmoid((torch.log(u + eps) - torch.log(1 - u + eps) + p) / beta)
    s = s * (eta - gamma) + gamma
    s = s.clamp(0, 1)
    return s


class Hooker:
    """hooks/ff_hooks.py, hooks/norm_hook.py and base_masking_fn of hooks/base.py: one counter-indexed lambda list."""

    def __init__(self, net, kind, masking="hard_discrete", eps=0.5):
        self.masking, self.eps, self.hook_counter, self.lambs, self.handles = masking, eps, 0, [], []
        for name, module in net.named_modules():
            last = name.split(".")[-1]
            if kind == "ff" and "ff" in last:
                actual, width = module.net[0], module.net[0].proj.out_features
            elif kind == "norm" and "norm1_context" in last:
                actual, width = module.linear, module.linear.out_features
            else:
                continue
            self.lambs.append((torch.ones(width, dtype=torch.float32) * 3).requires_grad_())
            self.handles.append(actual.register_forward_hook(self.hook_fn))

    def hook_fn(self, module, args, output):
        lamb = self.lambs[self.hook_counter].view(1, 1, -1)
        if self.masking == "hard_discrete":
            mask = hard_concrete_distribution(lamb, eps=self.eps)
        else:  # continues2binary
            mask = (lamb > 0).float()
        if output.dim() == 2:
            mask = mask.squeeze(1)
        out = (output * mask).to(output.dtype)
        self.hook_counter = (self.hook_counter + 1) % len(self.lambs)
        return out

    def remove(self):
        for h in self.handles:
            h.remove()


def inference_preparation_phase(pipe, prompt, generator, num_inference_steps, size):
    """models/flux.py:194-312."""
    prompt_embeds, pooled, text_ids = pipe.encode_prompt(prompt=prompt, prompt_2=None, max_sequence_length=32)
    latents, ids = pipe.prepare_latents(
        1, pipe.transformer.config.in_channels // 4, size, size, prompt_embeds.dtype, torch.device("cpu"), generator, None
    )
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    cfg = pipe.scheduler.config
    mu = calculate_shift(
        latents.shape[1], cfg.base_image_seq_len, cfg.max_image_seq_len, cfg.base_shift, cfg.max_shift
    )
    timesteps, _ = retrieve_timesteps(pipe.scheduler, num_inference_steps, "cpu", None, sigmas, mu=mu)
    return SimpleNamespace(
        latents=latents, prompt_embeds=prompt_embeds, pooled=pooled, text_ids=text_ids, ids=ids, timesteps=timesteps
    )


def inference_denoising_step(pipe, t, prep, step_index):
    """models/flux.py:314-365, guidance None (schnell)."""
    latents = prep.latents
    timestep = t.expand(latents.shape[0]).to(latents.dtype)
    noise_pred = pipe.transformer(
        hidden_states=latents, timestep=timestep / 1000, guidance=None, pooled_projections=prep.pooled,
        encoder_hidden_states=prep.prompt_embeds, txt_ids=prep.text_ids, img_ids=prep.ids, return_dict=False,
    )[0]
    pipe.scheduler._step_index = step_index
    return pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]


@torch.no_grad()
def generate_latents(pipe, prompt, seed, steps, size):
    """data/promptdataset.py:181-198."""
    prep = inference_preparation_phase(pipe, prompt, torch.Generator("cpu").manual_seed(seed), steps, size)
    latents = [prep.latents]
    for i, t in enumerate(prep.timesteps):
        prep.latents = inference_denoising_step(pipe, t, prep, i)
        latents.append(prep.latents)
    return latents, prep


def train(pipe, rows, seed, steps, size, epochs, beta, lr, accumulate=4):
    """scripts/train.py:228-340 for rows (prompt, target, value). The attention gates (lr 0) are left out."""
    hookers = [Hooker(pipe.transformer, "ff"), Hooker(pipe.transformer, "norm")]
    trainable_lambs = hookers[0].lambs + hookers[1].lambs
    optimizer = torch.optim.AdamW([{"params": h.lambs, "lr": lr} for h in hookers])
    loss_func = torch.nn.MSELoss()
    optimizer.zero_grad()
    for _ in range(epochs):
        for idx, (prompt, target, value) in enumerate(rows):
            intermediate_latents, prep = generate_latents(pipe, prompt, seed, steps, size)
            latents = intermediate_latents.pop()
            latents.requires_grad = True
            loss = loss_func(target, latents)
            if not value:
                loss = loss * beta
            (loss / accumulate).backward()
            grad = latents.grad.detach()
            for k, t in enumerate(reversed(prep.timesteps)):
                current = intermediate_latents[-(k + 1)].detach()
                current.requires_grad = True
                prep.latents = current
                out = inference_denoising_step(pipe, t, prep, len(prep.timesteps) - k - 1)
                lamb_grads = torch.autograd.grad(out, trainable_lambs, grad_outputs=grad, retain_graph=True)
                for lamb, lamb_grad in zip(trainable_lambs, lamb_grads):
                    if lamb.grad is None:
                        lamb.grad = lamb_grad
                    else:
                        lamb.grad += lamb_grad
                grad = torch.autograd.grad(out, current, grad_outputs=grad)
            if idx % accumulate == 0:
                optimizer.step()
                optimizer.zero_grad()
    for h in hookers:
        h.remove()
    return hookers


@torch.no_grad()
def flowedit_flux(pipe, x_src, src_prompt, tar_prompt, T_steps=28, src_guidance_scale=1.5, tar_guidance_scale=5.5, n_max=24):
    """data/data_prepare.py:70-251 with n_avg 1 and n_min 0."""
    scheduler = pipe.scheduler
    h, w = x_src.shape[2] * pipe.vae_scale_factor, x_src.shape[3] * pipe.vae_scale_factor
    x_src, ids = pipe.prepare_latents(
        x_src.shape[0], pipe.transformer.config.in_channels // 4, h, w, x_src.dtype, x_src.device, None, x_src
    )
    x_src_packed = pipe._pack_latents(x_src, *x_src.shape)
    cfg = scheduler.config
    mu = calculate_shift(
        x_src_packed.shape[1], cfg.base_image_seq_len, cfg.max_image_seq_len, cfg.base_shift, cfg.max_shift
    )
    sigmas = np.linspace(1.0, 1 / T_steps, T_steps)
    timesteps, T_steps = retrieve_timesteps(scheduler, T_steps, "cpu", timesteps=None, sigmas=sigmas, mu=mu)
    src = pipe.encode_prompt(prompt=src_prompt, prompt_2=None)
    tar = pipe.encode_prompt(prompt=tar_prompt, prompt_2=None)

    def calc_v_flux(latents, cond, guidance, t):
        return pipe.transformer(
            hidden_states=latents, timestep=t.expand(latents.shape[0]) / 1000, guidance=torch.tensor([guidance]),
            encoder_hidden_states=cond[0], txt_ids=cond[2], img_ids=ids, pooled_projections=cond[1], return_dict=False,
        )[0]

    zt_edit = x_src_packed.clone()
    for i, t in enumerate(timesteps):
        if T_steps - i > n_max:
            continue
        scheduler._init_step_index(t)
        t_i = scheduler.sigmas[scheduler.step_index]
        t_im1 = scheduler.sigmas[scheduler.step_index + 1]
        fwd_noise = torch.randn_like(x_src_packed)
        zt_src = (1 - t_i) * x_src_packed + (t_i) * fwd_noise
        zt_tar = zt_edit + zt_src - x_src_packed
        Vt_src = calc_v_flux(zt_src, src, src_guidance_scale, t)
        Vt_tar = calc_v_flux(zt_tar, tar, tar_guidance_scale, t)
        zt_edit = (zt_edit.to(torch.float32) + (t_im1 - t_i) * (Vt_tar - Vt_src)).to(Vt_tar.dtype)
    return zt_edit


def filter_positions(scores, filter_ratio):
    """utils/utils_train.py:244-254; scores has one entry per row, 0 for keep rows."""
    pos = [1 for _ in scores]
    scores = torch.tensor(scores)
    threshold = torch.quantile(scores, filter_ratio)
    for idx, score in enumerate(scores):
        if score > threshold:
            pos[idx] = 0
            pos[idx + 1] = 0
    return [i for i, p in enumerate(pos) if p == 1]
