# MIT License — Copyright (c) 2026 CEUniverse authors
"""HiRM (Hidden Representation Misdirection for Text-to-Image Unlearning).

Clean-room reimplementation of HiRM (upstream ``third_party/HiRM/train.py``
& ``utils.py``) onto ``SDUNetBackbone.text_encoder`` with dynamic transformer
layer indexing (no hardcoded ``layers[11]``) and automatic hook cleanup.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}

TuneMode = Literal[
    "first-attn",
    "final-attn",
    "mix-attn",
    "attn-only",
    "mlp-only",
    "mlp-attn",
    "all",
]


class HParams(BaseModel):
    """Hyperparameters matching HiRM (``third_party/HiRM/train.py`` & ``utils.py``)."""

    tune_mode: TuneMode = "first-attn"
    target_layer: int = -1
    steering_coeff: float = Field(default=5000.0, gt=0.0)
    epochs: int = Field(default=50, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    beta1: float = 0.9
    beta2: float = 0.98
    eps: float = 1e-6
    weight_decay: float = Field(default=1e-8, ge=0.0)


def select_hirm_text_encoder_params(
    backbone: Backbone, tune_mode: TuneMode
) -> tuple[list[str], list[nn.Parameter]]:
    """Freeze all non-selected weights and return selected text_encoder param keys & tensors."""
    backbone.unet.eval()
    backbone.unet.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)

    te = backbone.text_encoder
    te.requires_grad_(False)
    tm = getattr(te, "text_model", te)
    layers = getattr(getattr(tm, "encoder", None), "layers", None)
    n_layers = len(layers) if layers is not None else 0
    if n_layers == 0:
        raise RuntimeError("HiRM expected text_model.encoder.layers on text_encoder.")
    last_idx = n_layers - 1

    use_mlp0 = tune_mode in ("mlp-only", "mlp-attn", "mlp-final-attn", "first-attn", "mix-attn")
    use_attn0 = tune_mode in ("first-attn", "mix-attn")
    use_attn_last = tune_mode in ("final-attn", "mix-attn")
    use_all_attn = tune_mode in ("attn-only", "mlp-attn")
    use_all = tune_mode == "all"

    selected_keys: list[str] = []
    selected_params: list[nn.Parameter] = []
    for full_k, param in backbone._all_param_map().items():
        if not full_k.startswith("text_encoder."):
            continue
        norm = full_k.removeprefix("text_encoder.")
        match = False
        if use_all:
            match = True
        else:
            if use_mlp0 and ".layers.0.mlp.fc" in norm:
                match = True
            if use_attn0 and ".layers.0.self_attn." in norm:
                match = True
            if use_attn_last and f".layers.{last_idx}.self_attn." in norm:
                match = True
            if use_all_attn and ".self_attn." in norm:
                match = True
        if match:
            param.requires_grad_(True)
            selected_keys.append(full_k)
            selected_params.append(param)

    if not selected_params:
        raise RuntimeError(f"HiRM tune_mode={tune_mode!r} matched zero text_encoder parameters.")
    return selected_keys, selected_params


def build_hirm_steering_vector(
    seq_len: int,
    hidden_dim: int,
    steering_coeff: float,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create normalized positive random target activation vector scaled by ``steering_coeff``."""
    raw = torch.rand((1, seq_len, hidden_dim), generator=generator, device=device, dtype=dtype)
    unit = raw / raw.norm(p=2).clamp_min(1e-12)
    return unit * float(steering_coeff)


def compute_hirm_loss(
    activations: torch.Tensor,
    control_vector: torch.Tensor,
) -> torch.Tensor:
    """HiRM MSE activation steering objective against ``control_vector``."""
    return F.mse_loss(activations, control_vector.expand_as(activations))


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute HiRM activation steering on ``backbone.text_encoder``."""
    if not spec.erase:
        raise ValueError("HiRM requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    before_all = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}
    selected_keys, trainable_params = select_hirm_text_encoder_params(backbone, hp.tune_mode)

    te = backbone.text_encoder
    tm = getattr(te, "text_model", te)
    layers = tm.encoder.layers
    target_layer_mod = layers[hp.target_layer].self_attn.out_proj

    max_len = int(getattr(backbone.tokenizer, "model_max_length", 77))
    tokenized = backbone.tokenizer(
        list(spec.erase),
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).input_ids.to(backbone.device)

    hidden_dim = int(getattr(tm.config, "hidden_size", 768))
    control_vecs = torch.cat(
        [
            build_hirm_steering_vector(
                tokenized.shape[1],
                hidden_dim,
                hp.steering_coeff,
                generator=gen,
                device=backbone.device,
                dtype=torch.float32,
            )
            for _ in spec.erase
        ],
        dim=0,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=hp.lr,
        betas=(hp.beta1, hp.beta2),
        eps=hp.eps,
        weight_decay=hp.weight_decay,
    )

    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        captured.append(tensor)

    handle = target_layer_mod.register_forward_hook(_hook)
    loss_history: list[float] = []
    logger.info(
        "HiRM start | concepts=%s tune_mode=%s target_layer=%d epochs=%d coeff=%.1f",
        spec.erase,
        hp.tune_mode,
        hp.target_layer,
        hp.epochs,
        hp.steering_coeff,
    )

    try:
        te.train()
        for _epoch in range(hp.epochs):
            captured.clear()
            optimizer.zero_grad(set_to_none=True)
            _ = te(input_ids=tokenized)
            if not captured:
                raise RuntimeError("HiRM target module hook did not capture any activations.")
            acts = captured[-1].to(torch.float32)
            loss = compute_hirm_loss(acts, control_vecs)
            loss.backward()
            optimizer.step()
            loss_history.append(float(loss.detach().item()))
    finally:
        handle.remove()

    te.eval()
    te.requires_grad_(False)

    selected_set = set(selected_keys)
    max_frozen_abs = 0.0
    n_changed = 0
    with torch.no_grad():
        for full_k, param in backbone._all_param_map().items():
            cur = param.detach().cpu()
            if not torch.isfinite(cur).all():
                raise RuntimeError(f"Non-finite parameter after HiRM: {full_k}")
            diff = float((cur.double() - before_all[full_k].double()).abs().max().item()) if cur.numel() > 0 else 0.0
            if full_k in selected_set:
                if diff > 0.0:
                    n_changed += 1
            else:
                max_frozen_abs = max(max_frozen_abs, diff)
    if max_frozen_abs > 0.0:
        raise RuntimeError(f"Frozen parameters modified during HiRM: max_abs={max_frozen_abs:.3e}")

    wall_s = time.perf_counter() - t0
    return {
        "edited": selected_keys,
        "metrics": {
            "n_tensors": len(selected_keys),
            "n_changed": n_changed,
            "max_frozen_abs_diff": max_frozen_abs,
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "wall_s": round(wall_s, 4),
        },
    }
