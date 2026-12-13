# MIT License — Copyright (c) 2026 CEUniverse authors
"""TICoE (Precise Concept Erasure through Text-Image Collaboration).

Clean-room reimplementation of TICoE (Li et al., CVPR 2026, ``arXiv:2604.15829``,
``github.com/OpenAscent-L/TICoE``) combining:
  - Continuous Convex Concept Manifold (CCCM): Dirichlet convex mixtures over
    layer-normalized concept prompt-bank embeddings.
  - Hierarchical Visual Representation Learning (HVRL): multi-scale latent
    Transformer fusion trained jointly with the UNet against frozen negative-guidance
    teacher targets.
"""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone, TextCond
from ceu.ops.params import clone_frozen_unet, configure_trainable_params
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching TICoE (CVPR 2026, ``arXiv:2604.15829``)."""

    model_config = ConfigDict(extra="forbid")

    iterations: int = Field(default=30, ge=1)
    lr: float = Field(default=1e-5, gt=0.0)
    negative_guidance: float = Field(default=1.0, ge=0.0)
    temperature: float = Field(default=0.7, gt=0.0)
    lambda_hvrl: float = Field(default=0.5, ge=0.0)
    noise_std: float = Field(default=0.001, ge=0.0)
    prompt_resample_interval: int = Field(default=5, ge=1)
    num_ref_latents: int = Field(default=4, ge=1)
    ddim_steps: int = Field(default=10, ge=2)
    hvrl_depth: int = Field(default=2, ge=1)
    hvrl_scales: list[float] = Field(default_factory=lambda: [1.0, 0.75, 0.5])
    selector: Literal["xattn", "full"] = "full"
    templates: list[str] = Field(
        default_factory=lambda: [
            "{}",
            "a photo of {}",
            "an image of {}",
            "a close-up of {}",
            "a painting of {}",
        ]
    )


class TICoEHVRL(nn.Module):
    """Hierarchical Visual Representation Learning (``ticoe/hvrl.py``)."""

    def __init__(
        self,
        in_channels: int = 4,
        num_heads: int = 4,
        depth: int = 2,
        scales: Sequence[float] = (1.0, 0.75, 0.5),
        residual_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.scales = tuple(float(s) for s in scales)
        self.residual_weight = float(residual_weight)
        valid_heads = num_heads if in_channels % num_heads == 0 else 1
        self.transformer_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=int(in_channels),
                    nhead=int(valid_heads),
                    dim_feedforward=int(in_channels) * 4,
                    batch_first=True,
                )
                for _ in range(int(depth))
            ]
        )

    @staticmethod
    def _sinusoidal_position_embedding(
        seq_len: int,
        dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, dim))
        )
        emb = torch.zeros(seq_len, dim, device=device, dtype=torch.float32)
        emb[:, 0::2] = torch.sin(pos * div_term)
        if dim > 1:
            emb[:, 1::2] = torch.cos(pos * div_term[: emb[:, 1::2].shape[1]])
        return emb.unsqueeze(0).to(dtype=dtype)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        bsz, ch, height, width = latent.shape
        groups: list[torch.Tensor] = []
        for s in self.scales:
            scaled_sz = (max(1, int(height * s)), max(1, int(width * s)))
            scaled = F.interpolate(latent, size=scaled_sz, mode="bilinear", align_corners=False)
            groups.append(scaled.flatten(2).transpose(1, 2))

        tokens = torch.cat(groups, dim=1)
        tokens = tokens + self._sinusoidal_position_embedding(
            int(tokens.size(1)), int(tokens.size(-1)), tokens.device, tokens.dtype
        )
        for block in self.transformer_blocks:
            tokens = block(tokens)
        fused = tokens[:, : height * width, :].transpose(1, 2).reshape(bsz, ch, height, width)
        return latent + self.residual_weight * fused


@torch.no_grad()
def build_cccm_prompt_bank(backbone: Backbone, prompts: list[str]) -> torch.Tensor:
    """Encode concept prompt bank and apply final-dim LayerNorm."""
    tc = backbone.encode(prompts, grad=False)
    return F.layer_norm(tc.tokens.detach(), tc.tokens.shape[-1:])


@torch.no_grad()
def sample_cccm_embedding(
    bank: torch.Tensor,
    *,
    temperature: float = 0.7,
    noise_std: float = 0.001,
) -> torch.Tensor:
    """Sample convex Dirichlet combination over ``bank`` with optional noise & LayerNorm."""
    n_prompts = int(bank.size(0))
    conc = torch.full((n_prompts,), 1.0 / float(temperature), device=bank.device, dtype=torch.float32)
    weights = torch.distributions.Dirichlet(conc).sample().to(dtype=bank.dtype).view(n_prompts, 1, 1)
    mixed = (bank * weights).sum(dim=0, keepdim=True)
    if noise_std > 0:
        mixed = mixed + torch.randn_like(mixed) * float(noise_std)
    return F.layer_norm(mixed, mixed.shape[-1:])


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run TICoE text-image collaborative erasure and save UNet delta."""
    if not spec.erase:
        raise ValueError("TICoE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    teacher = clone_frozen_unet(backbone)
    for p in backbone.text_encoder.parameters():
        p.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)

    edited_keys, unet_params = configure_trainable_params(backbone, hp.selector)

    in_ch = int(getattr(backbone.unet.config, "in_channels", 4))
    hvrl = TICoEHVRL(
        in_channels=in_ch,
        num_heads=min(4, in_ch),
        depth=hp.hvrl_depth,
        scales=hp.hvrl_scales,
        residual_weight=hp.lambda_hvrl,
    ).to(device=backbone.device, dtype=backbone.dtype)
    hvrl.train()

    opt = torch.optim.Adam(
        [
            {"params": unet_params, "lr": float(hp.lr)},
            {"params": list(hvrl.parameters()), "lr": float(hp.lr) * 5.0},
        ]
    )

    prompts = [t.format(c) for c in spec.erase for t in (hp.templates or ["{}"])]
    prompts_tc = backbone.encode(prompts, grad=False)
    bank = F.layer_norm(prompts_tc.tokens.detach(), prompts_tc.tokens.shape[-1:])

    anchor_str = (
        spec.anchor.strip()
        if isinstance(spec.anchor, str) and spec.anchor.strip()
        else (spec.anchor[0].strip() if isinstance(spec.anchor, list) and spec.anchor else "")
    )
    uncond_tc = backbone.encode([anchor_str], grad=False)
    uncond_tok = uncond_tc.tokens.detach()

    sched = DDIMScheduler.from_config(backbone.scheduler.config)
    sched.set_timesteps(int(hp.ddim_steps), device=backbone.device)
    n_train_ts = int(getattr(backbone._ddpm_scheduler.config, "num_train_timesteps", 1000))

    # Synthesize compact in-memory reference latents using frozen teacher UNet
    backbone.unet.eval()
    ref_latents: list[torch.Tensor] = []
    rollout_depth = max(1, hp.ddim_steps - 1)
    for i in range(int(hp.num_ref_latents)):
        idx = i % bank.shape[0]
        tc_i = TextCond(
            tokens=bank[idx : idx + 1],
            pooled=None,
            mask=prompts_tc.mask[idx : idx + 1],
            eot_index=prompts_tc.eot_index[idx : idx + 1],
        )
        z_i = backbone.denoise_to(
            rollout_depth,
            tc_i,
            seed=spec.seed + i,
            n_steps=int(hp.ddim_steps),
            guidance_scale=5.0,
            uncond=uncond_tc,
        ).detach()
        ref_latents.append(z_i)

    losses: list[float] = []
    text_emb: torch.Tensor | None = None
    backbone.unet.train()

    try:
        for step in range(int(hp.iterations)):
            if step % int(hp.prompt_resample_interval) == 0 or text_emb is None:
                text_emb = sample_cccm_embedding(
                    bank,
                    temperature=hp.temperature,
                    noise_std=hp.noise_std,
                )

            z0 = ref_latents[step % len(ref_latents)]
            t_bin = random.randrange(int(hp.ddim_steps))
            lo = int(t_bin * n_train_ts / int(hp.ddim_steps))
            hi = max(lo + 1, int((t_bin + 1) * n_train_ts / int(hp.ddim_steps)))
            ts = torch.randint(lo, hi, (1,), device=backbone.device, dtype=torch.long)

            noise = torch.randn_like(z0)
            noisy = backbone.add_noise(z0, noise, ts)

            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                fused = hvrl(noisy)
                with torch.no_grad():
                    t_lat = torch.cat([fused.detach(), fused.detach()], dim=0)
                    t_ts = torch.cat([ts, ts], dim=0)
                    t_emb = torch.cat([text_emb, uncond_tok], dim=0)
                    t_pred = teacher(t_lat, t_ts, encoder_hidden_states=t_emb).sample
                    c_teacher, u_teacher = t_pred.chunk(2, dim=0)
                    target = (u_teacher - float(hp.negative_guidance) * (c_teacher - u_teacher)).detach()

                s_pred = backbone.unet(fused, ts, encoder_hidden_states=text_emb).sample
                loss = F.mse_loss(s_pred.float(), target.float())
                loss.backward()
            opt.step()
            losses.append(float(loss.detach().item()))
    finally:
        backbone.unet.eval()
        del teacher, hvrl

    wall_s = time.perf_counter() - t0
    logger.info("TICoE finished | steps=%d final_loss=%.6f edited=%d", hp.iterations, losses[-1], len(edited_keys))

    return {
        "edited": edited_keys,
        "metrics": {
            "n_prompt_bank": int(bank.shape[0]),
            "n_edited_params": len(edited_keys),
            "final_loss": losses[-1] if losses else 0.0,
            "wall_s": round(wall_s, 4),
        },
    }
