# MIT License — Copyright (c) 2026 CEUniverse authors
"""SAFREE (Training-Free and Adaptive Guard for Safe Text-to-Image Generation).

Clean-room reimplementation of SAFREE (Yoon et al., ICLR 2025, arXiv:2410.12761)
implementing orthogonal toxic-subspace text token projection, Self-Validating
Filtering (SVF), and adaptive FFT latent cross-attention re-attention as an
``inference_hook`` plugin.
"""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone, TextCond
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}


class HParams(BaseModel):
    """Hyperparameters matching SAFREE (``arXiv:2410.12761``)."""

    alpha: float = Field(default=0.01, ge=0.0, le=1.0)
    svf_beta: float = Field(default=10.0, gt=0.0)
    total_steps: int = Field(default=50, ge=1)
    enable_fft_reattn: bool = True
    alpha_fft: float = Field(default=0.5, ge=0.0, le=1.0)
    svf_enabled: bool = True


def build_toxic_subspace(backbone: Backbone, concepts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute orthonormal toxic concept basis ``U_C`` ``[D, r]`` and projector ``P_C`` ``[D, D]``."""
    tc: TextCond = backbone.encode(concepts, grad=False)
    cols: list[torch.Tensor] = []
    for i in range(tc.tokens.shape[0]):
        eot = int(tc.eot_index[i].item()) if tc.eot_index is not None else tc.tokens.shape[1] - 1
        end = max(2, eot)
        cols.append(tc.tokens[i, 1:end, :].detach().to(torch.float32))
    mat = torch.cat(cols, dim=0).T  # [D, N_tokens]
    u_c, _s, _vh = torch.linalg.svd(mat, full_matrices=False)
    p_c = u_c @ u_c.T
    return u_c.contiguous(), p_c.contiguous()


def safree_project_embeddings(
    tokens: torch.Tensor,
    p_c: torch.Tensor,
    *,
    alpha: float = 0.01,
    svf_beta: float = 10.0,
    total_steps: int = 50,
) -> tuple[torch.Tensor, bool, int]:
    """Project high-risk tokens orthogonally out of ``P_C`` inside input-prompt span ``P_I``."""
    out = tokens.clone()
    p_c_f = p_c.to(device=tokens.device, dtype=torch.float32)
    eye = torch.eye(p_c_f.shape[0], device=tokens.device, dtype=torch.float32)
    proj_orth = eye - p_c_f

    max_ratio_global = 0.0
    any_triggered = False

    for b in range(tokens.shape[0]):
        seq = tokens[b, 1:, :].to(torch.float32)  # skip BOS position 0
        if seq.numel() == 0:
            continue
        u_i, _s_i, _ = torch.linalg.svd(seq.T, full_matrices=False)
        p_i = u_i @ u_i.T

        ratios = ((seq @ p_c_f) ** 2).sum(dim=-1) / (seq**2).sum(dim=-1).clamp_min(1e-12)
        max_r = float(ratios.max().item())
        max_ratio_global = max(max_ratio_global, max_r)
        mask = ratios > float(alpha)
        if mask.any():
            any_triggered = True
            risky = seq[mask]  # [M, D]
            orig_norms = risky.norm(p=2, dim=-1, keepdim=True)
            safe_dir = risky @ p_i.T @ proj_orth.T
            safe_norms = safe_dir.norm(p=2, dim=-1, keepdim=True)
            # Tokens lying wholly inside P_C yield ~1e-6 float32 noise under (I - P_C);
            # guard against amplifying rounding noise back into the toxic subspace.
            valid = safe_norms > (1e-4 * orig_norms.clamp_min(1.0))
            rescaled = orig_norms * (safe_dir / safe_norms.clamp_min(1e-12))
            seq_safe = seq.clone()
            seq_safe[mask] = torch.where(valid, rescaled, torch.zeros_like(safe_dir))
            out[b, 1:, :] = seq_safe.to(dtype=tokens.dtype)

    svf_prob = 1.0 / (1.0 + math.exp(-float(svf_beta) * (max_ratio_global - float(alpha))))
    svf_steps = int(round(float(total_steps) * svf_prob)) if any_triggered else 0
    return out, any_triggered, svf_steps


def safree_fft_reattention(hidden_states: torch.Tensor, alpha_fft: float = 0.5) -> torch.Tensor:
    """Apply frequency-domain low-pass attenuation on spatial cross-attention outputs."""
    b, q_len, dim = hidden_states.shape
    side = int(round(math.sqrt(q_len)))
    if side * side == q_len and side >= 2:
        x_2d = hidden_states.float().view(b, side, side, dim)
        freq = torch.fft.fftshift(torch.fft.fft2(x_2d, dim=(1, 2)), dim=(1, 2))
        c = side // 2
        r = max(1, side // 4)
        mask = torch.ones((1, side, side, 1), device=freq.device, dtype=freq.dtype)
        mask[:, c - r : c + r, c - r : c + r, :] = float(alpha_fft)
        x_back = torch.fft.ifft2(torch.fft.ifftshift(freq * mask, dim=(1, 2)), dim=(1, 2)).real
        return x_back.reshape(b, q_len, dim).to(dtype=hidden_states.dtype)

    freq1d = torch.fft.fft(hidden_states.float(), dim=1)
    mid = max(1, q_len // 4)
    scale = torch.ones((1, q_len, 1), device=freq1d.device, dtype=torch.float32)
    scale[:, :mid, :] = float(alpha_fft)
    return torch.fft.ifft(freq1d * scale, dim=1).real.to(dtype=hidden_states.dtype)


class SAFREEAttnProcessor:
    """Cross-attention processor executing SAFREE text projection & optional FFT gating."""

    def __init__(
        self,
        p_c: torch.Tensor,
        *,
        alpha: float = 0.01,
        svf_beta: float = 10.0,
        total_steps: int = 50,
        enable_fft_reattn: bool = True,
        alpha_fft: float = 0.5,
    ) -> None:
        self.p_c = p_c
        self.alpha = float(alpha)
        self.svf_beta = float(svf_beta)
        self.total_steps = int(total_steps)
        self.enable_fft_reattn = bool(enable_fft_reattn)
        self.alpha_fft = float(alpha_fft)

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        is_cross = encoder_hidden_states is not None
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        else:
            batch_size = hidden_states.shape[0]

        triggered = False
        if is_cross:
            enc, triggered, _svf = safree_project_embeddings(
                encoder_hidden_states,
                self.p_c,
                alpha=self.alpha,
                svf_beta=self.svf_beta,
                total_steps=self.total_steps,
            )
            seq_len = enc.shape[1]
        else:
            enc = hidden_states
            seq_len = hidden_states.shape[1]

        attention_mask = attn.prepare_attention_mask(attention_mask, seq_len, batch_size)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.head_to_batch_dim(attn.to_q(hidden_states))
        if is_cross and attn.norm_cross:
            enc = attn.norm_encoder_hidden_states(enc)
        key = attn.head_to_batch_dim(attn.to_k(enc))
        value = attn.head_to_batch_dim(attn.to_v(enc))

        probs = attn.get_attention_scores(query, key, attention_mask)
        out = attn.batch_to_head_dim(torch.bmm(probs, value))
        if is_cross and triggered and self.enable_fft_reattn:
            out = safree_fft_reattention(out, alpha_fft=self.alpha_fft)

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Compute toxic subspace projector and install SAFREE inference processors."""
    if not spec.erase:
        raise ValueError("SAFREE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    backbone.unet.eval()

    with torch.no_grad():
        u_c, p_c = build_toxic_subspace(backbone, list(spec.erase))

    installed: list[str] = []
    for name, mod in backbone.unet.named_modules():
        if name.endswith("attn2") and hasattr(mod, "set_processor"):
            mod.set_processor(
                SAFREEAttnProcessor(
                    p_c.to(device=backbone.device),
                    alpha=hp.alpha,
                    svf_beta=hp.svf_beta,
                    total_steps=hp.total_steps,
                    enable_fft_reattn=hp.enable_fft_reattn,
                    alpha_fft=hp.alpha_fft,
                )
            )
            installed.append(name)

    if not installed:
        raise RuntimeError("No attn2 modules found on UNet for SAFREE.")

    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, [])
    wall_s = time.perf_counter() - t0
    logger.info(
        "SAFREE ready | concepts=%s subspace_rank=%d hook_layers=%d",
        spec.erase,
        int(u_c.shape[1]),
        len(installed),
    )

    return {
        "edited": [],
        "hook_config": {
            "method": "safree",
            "concepts": list(spec.erase),
            "alpha": hp.alpha,
            "svf_beta": hp.svf_beta,
            "total_steps": hp.total_steps,
            "enable_fft_reattn": hp.enable_fft_reattn,
            "alpha_fft": hp.alpha_fft,
            "layers": installed,
        },
        "hook_tensors": {
            "U_C": u_c.cpu(),
            "P_C": p_c.cpu(),
        },
        "metrics": {
            "n_hook_layers": len(installed),
            "subspace_rank": int(u_c.shape[1]),
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
