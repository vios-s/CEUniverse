# MIT License — Copyright (c) 2026 CEUniverse authors
"""Retyped from p1atdev/LECO @a93cb46 (Apache-2.0): lora.py (LoRAModule, LoRANetwork with "full"),
prompt_util.py (PromptEmbedsPair._erase/_enhance), train_util.py (concat_embeddings, predict_noise, diffusion) and the
loop body of train_lora.py. Only change: random draws come from ``gen`` (upstream: global RNG) and stay on one device."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRAModule(nn.Module):
    def __init__(self, lora_name, org_module, multiplier=1.0, lora_dim=4, alpha=1):
        super().__init__()
        self.lora_name = lora_name
        self.lora_dim = lora_dim
        if org_module.__class__.__name__ == "Linear":
            self.lora_down = nn.Linear(org_module.in_features, lora_dim, bias=False)
            self.lora_up = nn.Linear(lora_dim, org_module.out_features, bias=False)
        elif org_module.__class__.__name__ == "Conv2d":
            in_dim, out_dim = org_module.in_channels, org_module.out_channels
            self.lora_dim = min(self.lora_dim, in_dim, out_dim)
            self.lora_down = nn.Conv2d(
                in_dim, self.lora_dim, org_module.kernel_size, org_module.stride, org_module.padding, bias=False
            )
            self.lora_up = nn.Conv2d(self.lora_dim, out_dim, (1, 1), (1, 1), bias=False)
        alpha = lora_dim if alpha is None or alpha == 0 else alpha
        self.scale = alpha / self.lora_dim
        self.register_buffer("alpha", torch.tensor(alpha))
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.multiplier = multiplier
        self.org_module = org_module

    def apply_to(self):
        self.org_forward = self.org_module.forward
        self.org_module.forward = self.forward
        del self.org_module

    def forward(self, x):
        return self.org_forward(x) + self.lora_up(self.lora_down(x)) * self.multiplier * self.scale


class LoRANetwork(nn.Module):
    def __init__(self, unet, rank=4, multiplier=1.0, alpha=1.0):
        super().__init__()
        self.unet_loras = []
        for name, module in unet.named_modules():
            if module.__class__.__name__ in ["Transformer2DModel"]:
                for child_name, child_module in module.named_modules():
                    if child_module.__class__.__name__ in ["Linear", "Conv2d"]:
                        lora_name = ("lora_unet." + name + "." + child_name).replace(".", "_")
                        self.unet_loras.append(LoRAModule(lora_name, child_module, multiplier, rank, alpha))
        for lora in self.unet_loras:
            lora.apply_to()
            self.add_module(lora.lora_name, lora)

    def __enter__(self):
        for lora in self.unet_loras:
            lora.multiplier = 1.0

    def __exit__(self, exc_type, exc_value, tb):
        for lora in self.unet_loras:
            lora.multiplier = 0


def loss(target_latents, positive_latents, unconditional_latents, neutral_latents, guidance_scale, action):
    sign = -1 if action == "erase" else 1
    return torch.nn.MSELoss()(
        target_latents, neutral_latents + sign * guidance_scale * (positive_latents - unconditional_latents)
    )


def concat_embeddings(unconditional, conditional, n_imgs):
    return torch.cat([unconditional, conditional]).repeat_interleave(n_imgs, dim=0)


def predict_noise(unet, scheduler, timestep, latents, text_embeddings, guidance_scale=7.5):
    latent_model_input = scheduler.scale_model_input(torch.cat([latents] * 2), timestep)
    noise_pred = unet(latent_model_input, timestep, encoder_hidden_states=text_embeddings).sample
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    return noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)


@torch.no_grad()
def diffusion(unet, scheduler, latents, text_embeddings, total_timesteps=1000, start_timesteps=0, **kwargs):
    for timestep in scheduler.timesteps[start_timesteps:total_timesteps]:
        noise_pred = predict_noise(unet, scheduler, timestep, latents, text_embeddings, **kwargs)
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample
    return latents


def train(unet, network, noise_scheduler, optimizer, prompt_pairs, iterations, max_denoising_steps, gen,
          resolution, batch_size, guidance_scale=1.0, action="erase"):
    """``prompt_pairs``: list of (target, positive, unconditional, neutral) token embeddings."""
    for _ in range(iterations):
        with torch.no_grad():
            noise_scheduler.set_timesteps(max_denoising_steps)
            optimizer.zero_grad()
            target, positive, unconditional, neutral = prompt_pairs[torch.randint(0, len(prompt_pairs), (1,), generator=gen).item()]
            timesteps_to = torch.randint(1, max_denoising_steps, (1,), generator=gen).item()
            latents = torch.randn((batch_size, 4, resolution // 8, resolution // 8), generator=gen)
            latents = latents * noise_scheduler.init_noise_sigma
            with network:
                denoised_latents = diffusion(
                    unet, noise_scheduler, latents, concat_embeddings(unconditional, target, batch_size),
                    start_timesteps=0, total_timesteps=timesteps_to, guidance_scale=3,
                )
            noise_scheduler.set_timesteps(1000)
            current_timestep = noise_scheduler.timesteps[int(timesteps_to * 1000 / max_denoising_steps)]
            positive_latents, neutral_latents, unconditional_latents = (
                predict_noise(unet, noise_scheduler, current_timestep, denoised_latents,
                              concat_embeddings(unconditional, c, batch_size), guidance_scale=1).float()
                for c in (positive, neutral, unconditional)
            )
        with network:
            target_latents = predict_noise(
                unet, noise_scheduler, current_timestep, denoised_latents,
                concat_embeddings(unconditional, target, batch_size), guidance_scale=1,
            ).float()
        loss(target_latents, positive_latents, unconditional_latents, neutral_latents, guidance_scale, action).backward()
        optimizer.step()


def create_noise_scheduler(prediction_type="epsilon"):
    """model_util.create_noise_scheduler("ddim")."""
    from diffusers import DDIMScheduler

    return DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000,
                         clip_sample=False, prediction_type=prediction_type)
