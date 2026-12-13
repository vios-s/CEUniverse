# MIT License — Copyright (c) 2026 CEUniverse authors
"""Concept Steerers (K-Sparse Autoencoder Steering on Text-Encoder Activations).

Clean-room reimplementation of Concept Steerers (Kim et al., 2025,
``arXiv:2501.19066``, ``github.com/kim-dahye/steerers``) training or loading a
top-k sparse autoencoder (k-SAE) on CLIP text-encoder representations,
computing a sparse concept steering direction from contrastive or target
concept prompts, and installing a runtime forward hook on ``text_encoder``
with zero permanent model weight edits (``inference_hook`` / ``hook_config``).
"""
from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone, TextCond
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching Concept Steerers (``arXiv:2501.19066``)."""

    sae_checkpoint_path: str | None = None
    expansion_factor: int = Field(default=8, ge=1)
    k_sparse: int = Field(default=8, ge=1)
    steer_top_k: int = Field(default=4, ge=1)
    steer_lambda: float = Field(default=1.0)
    train_steps: int = Field(default=25, ge=1)
    lr: float = Field(default=1e-2, gt=0.0)
    use_contrast_pair: bool = True
    target_layer_idx: int = -1
    skip_bos: bool = True
    remove_existing_hooks: bool = True


class KSparseAutoencoder(nn.Module):
    """Top-k Sparse Autoencoder matching ``kim-dahye/steerers``."""

    def __init__(self, d_model: int, expansion_factor: int = 8, k_sparse: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_hid = int(d_model) * int(expansion_factor)
        self.k_sparse = min(int(k_sparse), self.d_hid)
        self.pre_bias = nn.Parameter(torch.zeros(self.d_model))
        self.encoder = nn.Linear(self.d_model, self.d_hid, bias=False)
        self.latent_bias = nn.Parameter(torch.zeros(self.d_hid))
        self.decoder = nn.Linear(self.d_hid, self.d_model, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.T)
            self._normalize_decoder()

    @torch.no_grad()
    def _normalize_decoder(self) -> None:
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Center by ``pre_bias``, apply ReLU encoder, and retain top-k activations."""
        centered = x - self.pre_bias
        pre_acts = F.relu(self.encoder(centered) + self.latent_bias)
        vals, idx = torch.topk(pre_acts, k=self.k_sparse, dim=-1)
        z_sparse = torch.zeros_like(pre_acts)
        z_sparse.scatter_(-1, idx, vals)
        return z_sparse

    def decode(self, z_sparse: torch.Tensor) -> torch.Tensor:
        """Decode sparse latents back to activation space."""
        return self.decoder(z_sparse) + self.pre_bias

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_sparse = self.encode(x)
        recons = self.decode(z_sparse)
        return recons, z_sparse


def compute_sae_reconstruction_loss(x: torch.Tensor, recons: torch.Tensor) -> torch.Tensor:
    """Mean squared reconstruction error across hidden features."""
    return F.mse_loss(recons.to(torch.float32), x.to(torch.float32))


def _load_pretrained_sae(
    path: str,
    d_model: int,
    expansion_factor: int,
    k_sparse: int,
    device: str | torch.device,
) -> KSparseAutoencoder:
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"k-SAE checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    enc_w = sd["encoder.weight"]
    d_hid, d_in = int(enc_w.shape[0]), int(enc_w.shape[1])
    if d_in != d_model:
        raise ValueError(f"SAE input dim {d_in} != text encoder hidden size {d_model}")
    exp = max(1, d_hid // d_model) if d_hid % d_model == 0 else expansion_factor
    sae = KSparseAutoencoder(d_model=d_model, expansion_factor=exp, k_sparse=min(k_sparse, d_hid))
    sae.load_state_dict(sd, strict=True)
    return sae.to(device=device, dtype=torch.float32)


def _extract_content_tokens(backbone: Backbone, prompts: list[str]) -> torch.Tensor:
    """Encode prompts and return non-BOS tokens up to EOT as ``[N_tok, D]``."""
    if not prompts:
        return torch.empty(0, 0, dtype=torch.float32)
    tc: TextCond = backbone.encode(prompts, grad=False)
    chunks: list[torch.Tensor] = []
    for i in range(tc.tokens.shape[0]):
        eot = int(tc.eot_index[i].item()) if tc.eot_index is not None else tc.tokens.shape[1] - 1
        end = max(2, eot)
        chunks.append(tc.tokens[i, 1:end, :].detach().to(torch.float32))
    return torch.cat(chunks, dim=0)  # [N_tok, D]


def compute_sparse_steering_delta(
    sae: KSparseAutoencoder,
    erase_acts: torch.Tensor,
    anchor_acts: torch.Tensor | None = None,
    *,
    steer_top_k: int = 4,
    use_contrast_pair: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sparse latent difference ``v_C`` and decoded steering shift ``delta_C``.

    At inference time, subtracting ``steer_lambda * delta_C`` attenuates target
    concept SAE features and optionally shifts activations toward the anchor.
    """
    with torch.no_grad():
        z_erase = sae.encode(erase_acts.to(torch.float32)).mean(dim=0)  # [d_hid]
        if use_contrast_pair and anchor_acts is not None and anchor_acts.numel() > 0:
            z_anchor = sae.encode(anchor_acts.to(torch.float32)).mean(dim=0)
            diff = z_erase - z_anchor
        else:
            diff = z_erase

        k_keep = min(int(steer_top_k), diff.numel())
        if k_keep < diff.numel():
            _, top_idx = torch.topk(diff.abs(), k=k_keep)
            v_c = torch.zeros_like(diff)
            v_c[top_idx] = diff[top_idx]
        else:
            v_c = diff

        # Linear combination of normalized decoder columns without adding pre_bias
        delta_c = sae.decoder(v_c.unsqueeze(0)).squeeze(0)  # [d_model]
    return v_c.contiguous(), delta_c.contiguous()


def remove_steering_hooks(backbone: Backbone) -> int:
    """Detach any CEUniverse Concept Steerer hooks from ``backbone.text_encoder``."""
    hooks = getattr(backbone.text_encoder, "_ceu_concept_steerer_hooks", None)
    if not hooks:
        return 0
    removed = 0
    for h in list(hooks):
        h.remove()
        removed += 1
    hooks.clear()
    return removed


def _resolve_hook_target(backbone: Backbone, target_layer_idx: int) -> tuple[str, nn.Module]:
    """Return ``(module_name, module)`` on ``text_encoder`` (supports transformers tiny/full CLIP)."""
    if target_layer_idx == -1:
        return "text_encoder", backbone.text_encoder
    tm = getattr(backbone.text_encoder, "text_model", backbone.text_encoder)
    enc = getattr(tm, "encoder", None)
    layers = getattr(enc, "layers", None) if enc is not None else None
    if layers is None or len(layers) == 0:
        return "text_encoder", backbone.text_encoder
    idx = target_layer_idx if target_layer_idx >= 0 else len(layers) + target_layer_idx
    if idx < 0 or idx >= len(layers):
        raise IndexError(f"target_layer_idx={target_layer_idx} out of range for {len(layers)} layers")
    prefix = "text_encoder.text_model" if hasattr(backbone.text_encoder, "text_model") else "text_encoder"
    return f"{prefix}.encoder.layers.{idx}", layers[idx]


def _make_steering_hook(
    delta_c: torch.Tensor,
    *,
    steer_lambda: float = 1.0,
    skip_bos: bool = True,
):
    """Build PyTorch forward hook subtracting ``steer_lambda * delta_c`` from token states."""

    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        hs = output[0] if isinstance(output, (tuple, dict)) or hasattr(output, "last_hidden_state") else output
        shift = delta_c.to(device=hs.device, dtype=hs.dtype).view(1, 1, -1) * float(steer_lambda)
        steered = hs.clone()
        if skip_bos and steered.ndim == 3 and steered.shape[1] > 1:
            steered[:, 1:, :] = steered[:, 1:, :] - shift
        else:
            steered = steered - shift

        if isinstance(output, tuple):
            return (steered, *output[1:])
        if hasattr(output, "last_hidden_state") and isinstance(output, dict):
            out_dict = dict(output)
            out_dict["last_hidden_state"] = steered
            return type(output)(**out_dict)
        return steered

    return _hook


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train/load k-SAE, extract sparse concept direction, and install text-encoder hook."""
    if not spec.erase:
        raise ValueError("Concept Steerers requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    # Snapshot both UNet and text_encoder so runtime-only contract is strictly audited
    all_before_cpu = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}
    backbone.unet.eval()
    backbone.text_encoder.eval()

    if hp.remove_existing_hooks:
        remove_steering_hooks(backbone)

    erase_acts = _extract_content_tokens(backbone, list(spec.erase)).to(device=backbone.device)
    d_model = int(erase_acts.shape[-1])
    anchor_prompts = list(spec.anchor) if spec.anchor else (list(spec.preserve) if spec.preserve else [])
    anchor_acts = (
        _extract_content_tokens(backbone, anchor_prompts).to(device=backbone.device)
        if anchor_prompts
        else None
    )

    losses: list[float] = []
    if hp.sae_checkpoint_path is not None:
        sae = _load_pretrained_sae(
            hp.sae_checkpoint_path,
            d_model=d_model,
            expansion_factor=hp.expansion_factor,
            k_sparse=hp.k_sparse,
            device=backbone.device,
        )
        sae.eval()
        with torch.no_grad():
            recons, _ = sae(erase_acts)
            losses.append(float(compute_sae_reconstruction_loss(erase_acts, recons).item()))
    else:
        sae = KSparseAutoencoder(
            d_model=d_model,
            expansion_factor=hp.expansion_factor,
            k_sparse=hp.k_sparse,
        ).to(device=backbone.device, dtype=torch.float32)
        sae.train()
        opt = torch.optim.AdamW(sae.parameters(), lr=hp.lr)
        pool_acts = (
            torch.cat([erase_acts, anchor_acts], dim=0)
            if anchor_acts is not None and anchor_acts.numel() > 0
            else erase_acts
        )
        for _step in range(hp.train_steps):
            opt.zero_grad(set_to_none=True)
            recons, _z = sae(pool_acts)
            loss = compute_sae_reconstruction_loss(pool_acts, recons)
            loss.backward()
            opt.step()
            sae._normalize_decoder()
            losses.append(float(loss.item()))
        sae.eval()

    v_c, delta_c = compute_sparse_steering_delta(
        sae,
        erase_acts,
        anchor_acts=anchor_acts,
        steer_top_k=hp.steer_top_k,
        use_contrast_pair=hp.use_contrast_pair,
    )

    hook_layer_name, hook_module = _resolve_hook_target(backbone, hp.target_layer_idx)
    handle = hook_module.register_forward_hook(
        _make_steering_hook(delta_c, steer_lambda=hp.steer_lambda, skip_bos=hp.skip_bos)
    )
    existing = getattr(backbone.text_encoder, "_ceu_concept_steerer_hooks", None)
    if existing is None:
        existing = []
        setattr(backbone.text_encoder, "_ceu_concept_steerer_hooks", existing)
    existing.append(handle)

    max_all_diff = max(
        (
            float((p.detach().cpu() - all_before_cpu[k]).abs().max().item())
            for k, p in backbone._all_param_map().items()
        ),
        default=0.0,
    )
    wall_s = time.perf_counter() - t0
    logger.info(
        "Concept Steerers ready | d_model=%d d_hid=%d k=%d delta_norm=%.4f layer=%s",
        d_model,
        sae.d_hid,
        sae.k_sparse,
        float(delta_c.norm().item()),
        hook_layer_name,
    )

    return {
        "edited": [],
        "hook_config": {
            "method": "concept_steerers",
            "concepts": list(spec.erase),
            "anchors": list(spec.anchor),
            "target_layer_idx": int(hp.target_layer_idx),
            "layers": [hook_layer_name],
            "steer_lambda": float(hp.steer_lambda),
            "k_sparse": int(sae.k_sparse),
            "d_hid": int(sae.d_hid),
            "steer_top_k": int(hp.steer_top_k),
            "skip_bos": bool(hp.skip_bos),
        },
        "hook_tensors": {
            "steering_delta": delta_c.detach().cpu(),
            "sparse_diff": v_c.detach().cpu(),
            "sae_encoder_weight": sae.encoder.weight.detach().cpu(),
            "sae_decoder_weight": sae.decoder.weight.detach().cpu(),
            "sae_pre_bias": sae.pre_bias.detach().cpu(),
            "sae_latent_bias": sae.latent_bias.detach().cpu(),
        },
        "metrics": {
            "n_hook_layers": 1,
            "sae_d_model": d_model,
            "sae_d_hid": int(sae.d_hid),
            "steering_delta_norm": float(delta_c.norm().item()),
            "final_sae_loss": losses[-1] if losses else 0.0,
            "max_frozen_abs_diff": max_all_diff,
            "wall_s": wall_s,
        },
    }
