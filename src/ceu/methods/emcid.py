# MIT License — Copyright (c) 2026 CEUniverse authors
"""EMCID (Mass Concept Erasure via Closed-Form Text-Encoder Editing).

Clean-room reimplementation of EMCID (Xiong et al., ICLR 2024, ``arXiv:2403.13807``,
``github.com/SilentView/EMCID``) performing two-stage localized editing on CLIP
``text_encoder`` ``mlp.fc2`` matrices:
  1) Optimize a target representation ``z*`` at ``z_layer`` aligning source concept
     tokens toward the destination/neutral representation with norm clamping.
  2) Distribute residual ``(z* - z_cur)`` across target ``mlp.fc2`` layers via
     float64 normal equations regularised by empirical preserve covariance.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching EMCID (``arXiv:2403.13807``)."""

    model_config = ConfigDict(extra="forbid")

    edit_layers: list[int] = Field(default_factory=lambda: [6, 7, 8, 9, 10])
    z_layer: int = Field(default=10, ge=0)
    v_num_grad_steps: int = Field(default=20, ge=1)
    v_lr: float = Field(default=0.5, gt=0.0)
    v_weight_decay: float = Field(default=0.5, ge=0.0)
    clamp_norm_factor: float = Field(default=4.0, gt=0.0)
    mom2_weight: float = Field(default=100.0, ge=0.0)
    templates: list[str] = Field(default_factory=lambda: ["{}", "a photo of {}", "an image of {}"])


def solve_emcid_normal_equations(
    cov: torch.Tensor,
    keys: torch.Tensor,
    residual: torch.Tensor,
    *,
    mom2_weight: float = 100.0,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Solve ``Delta W = R @ solve(mom2_weight * cov + K K^T + ridge * I, K)^T`` in float64.

    Args:
        cov: Second-moment covariance matrix ``[D_ff, D_ff]``.
        keys: Input key matrix ``K`` of shape ``[D_ff, M]``.
        residual: Distributed target residual ``R`` of shape ``[D_hidden, M]``.
    Returns:
        ``upd_matrix`` of shape ``[D_hidden, D_ff]`` in float64.
    """
    c64 = cov.detach().to(torch.float64)
    k64 = keys.detach().to(device=c64.device, dtype=torch.float64)
    r64 = residual.detach().to(device=c64.device, dtype=torch.float64)
    d_ff = int(c64.shape[0])
    eye = torch.eye(d_ff, dtype=torch.float64, device=c64.device)
    lhs = float(mom2_weight) * c64 + (k64 @ k64.T) + float(ridge) * eye
    adj_k = torch.linalg.solve(lhs, k64)  # [D_ff, M]
    return r64 @ adj_k.T  # [D_hidden, D_ff]


def _resolve_anchors(spec: RunSpec) -> list[str]:
    if isinstance(spec.anchor, str):
        a = spec.anchor.strip()
        return [a] * len(spec.erase)
    if len(spec.anchor) == 0:
        return [""] * len(spec.erase)
    if len(spec.anchor) == 1:
        return [str(spec.anchor[0]).strip()] * len(spec.erase)
    if len(spec.anchor) == len(spec.erase):
        return [str(x).strip() for x in spec.anchor]
    raise ValueError(f"anchor count ({len(spec.anchor)}) must match erase count ({len(spec.erase)})")


def _subject_token_positions(attn_mask: torch.Tensor) -> torch.Tensor:
    # Last non-padding token before or at EOT (clipped to valid range >= 1 when possible)
    lengths = attn_mask.sum(dim=1) - 1
    return lengths.clamp(min=0, max=int(attn_mask.shape[1]) - 1)


def _tokenize(backbone: Backbone, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    tok = backbone.tokenizer(
        prompts,
        padding="max_length",
        max_length=backbone.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return tok.input_ids.to(backbone.device), tok.attention_mask.to(backbone.device)


def _compute_target_z(
    backbone: Backbone,
    z_module: nn.Module,
    src_prompt: str,
    dest_prompt: str,
    *,
    num_steps: int,
    lr: float,
    weight_decay: float,
    clamp_norm_factor: float,
) -> torch.Tensor:
    """Optimize perturbed layer ``z_module`` output ``z*`` matching ``dest_prompt`` final state."""
    src_ids, src_mask = _tokenize(backbone, [src_prompt])
    dest_ids, dest_mask = _tokenize(backbone, [dest_prompt])
    src_pos = int(_subject_token_positions(src_mask)[0].item())
    dest_pos = int(_subject_token_positions(dest_mask)[0].item())

    with torch.no_grad():
        dest_final = backbone.text_encoder(input_ids=dest_ids)[0][0, dest_pos, :].detach()

    captured_z: dict[str, torch.Tensor] = {}

    def _capture_z(_mod: nn.Module, _inp: Any, out: Any) -> None:
        hs = out[0] if isinstance(out, tuple) else out
        captured_z["orig"] = hs.detach()

    cap_h = z_module.register_forward_hook(_capture_z)
    try:
        with torch.no_grad():
            _ = backbone.text_encoder(input_ids=src_ids)
    finally:
        cap_h.remove()

    h_orig = captured_z["orig"][0, src_pos, :].detach()  # [D]
    h_orig_norm = float(h_orig.float().norm().item())
    max_norm = float(clamp_norm_factor) * max(h_orig_norm, 1e-6)

    delta = torch.zeros_like(h_orig, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=float(lr))

    # Freeze text_encoder parameters while backpropagating only into delta
    orig_req = {n: p.requires_grad for n, p in backbone.text_encoder.named_parameters()}
    for p in backbone.text_encoder.parameters():
        p.requires_grad_(False)

    def _inject_delta(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        patched = hs.clone()
        patched[:, src_pos, :] = hs[:, src_pos, :] + delta.to(device=hs.device, dtype=hs.dtype).unsqueeze(0)
        if isinstance(out, tuple):
            return (patched, *out[1:])
        return patched

    inj_h = z_module.register_forward_hook(_inject_delta)
    try:
        for _step in range(int(num_steps)):
            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                final_hs = backbone.text_encoder(input_ids=src_ids)[0]
                src_vec = final_hs[0, src_pos, :].float()
                nll = F.mse_loss(src_vec, dest_final.float())
                wd = float(weight_decay) * ((delta.norm() / max(h_orig_norm, 1e-6)) ** 2)
                loss = nll + wd
                loss.backward()
            opt.step()
            with torch.no_grad():
                dn = float(delta.norm().item())
                if dn > max_norm:
                    delta.mul_(max_norm / dn)
    finally:
        inj_h.remove()
        for n, p in backbone.text_encoder.named_parameters():
            p.requires_grad_(orig_req[n])

    return (h_orig.float() + delta.detach().float()).to(dtype=h_orig.dtype)


def _gather_fc2_keys_and_zcur(
    backbone: Backbone,
    fc2_mod: nn.Linear,
    z_mod: nn.Module,
    prompts: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``prompts`` capturing mean ``fc2`` input keys ``[D_ff]`` and ``z_mod`` outputs ``[D_hidden]``."""
    ids, mask = _tokenize(backbone, prompts)
    pos = _subject_token_positions(mask)
    cap: dict[str, torch.Tensor] = {}

    def _fc2_hook(_mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
        cap["k"] = inp[0].detach()

    def _z_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        hs = out[0] if isinstance(out, tuple) else out
        cap["z"] = hs.detach()

    h1 = fc2_mod.register_forward_hook(_fc2_hook)
    h2 = z_mod.register_forward_hook(_z_hook)
    try:
        with torch.no_grad():
            _ = backbone.text_encoder(input_ids=ids)
    finally:
        h1.remove()
        h2.remove()

    b_idx = torch.arange(len(prompts), device=ids.device)
    k_vec = cap["k"][b_idx, pos, :].mean(dim=0)  # [D_ff]
    z_vec = cap["z"][b_idx, pos, :].mean(dim=0)  # [D_hidden]
    return k_vec.to(torch.float64), z_vec.to(torch.float64)


def _compute_preserve_cov(
    backbone: Backbone,
    fc2_mod: nn.Linear,
    preserve_prompts: list[str],
) -> torch.Tensor:
    """Compute empirical float64 covariance ``(K K^T) / N`` over preserve prompts."""
    ids, _mask = _tokenize(backbone, preserve_prompts)
    cap: dict[str, torch.Tensor] = {}

    def _fc2_hook(_mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
        cap["k"] = inp[0].detach()

    h = fc2_mod.register_forward_hook(_fc2_hook)
    try:
        with torch.no_grad():
            _ = backbone.text_encoder(input_ids=ids)
    finally:
        h.remove()

    mat = cap["k"].reshape(-1, cap["k"].shape[-1]).to(torch.float64)  # [N, D_ff]
    return (mat.T @ mat) / float(max(1, mat.shape[0]))


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run two-stage EMCID closed-form editing on CLIP ``text_encoder`` ``mlp.fc2``."""
    if not spec.erase:
        raise ValueError("EMCID requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    tm = getattr(backbone.text_encoder, "text_model", backbone.text_encoder)
    layers = tm.encoder.layers
    n_layers = len(layers)
    z_idx = min(int(hp.z_layer), n_layers - 1)
    active_layers = sorted({min(int(idx), n_layers - 1) for idx in hp.edit_layers if min(int(idx), n_layers - 1) <= z_idx})
    if not active_layers:
        active_layers = [z_idx]

    te_prefix = "text_encoder.text_model" if hasattr(backbone.text_encoder, "text_model") else "text_encoder"
    backbone.text_encoder.eval()
    backbone.unet.eval()

    anchors = _resolve_anchors(spec)
    templates = list(hp.templates) if hp.templates else ["{}"]
    preserve_prompts = list(spec.preserve) if spec.preserve else ["", "a scenic landscape", "an ordinary object"]

    # Stage 1: optimize z* per concept
    z_stars: list[torch.Tensor] = []
    for concept, dest in zip(spec.erase, anchors):
        z_s = _compute_target_z(
            backbone,
            layers[z_idx],
            concept,
            dest,
            num_steps=hp.v_num_grad_steps,
            lr=hp.v_lr,
            weight_decay=hp.v_weight_decay,
            clamp_norm_factor=hp.clamp_norm_factor,
        )
        z_stars.append(z_s.to(torch.float64))
    z_star_mat = torch.stack(z_stars, dim=0)  # [C, D_hidden]

    # Stage 2: closed-form residual distribution across active mlp.fc2 layers
    edited_keys: list[str] = []
    max_rel_edit = 0.0
    for idx, layer_idx in enumerate(active_layers):
        fc2: nn.Linear = layers[layer_idx].mlp.fc2
        cov_l = _compute_preserve_cov(backbone, fc2, preserve_prompts)

        ks_cols: list[torch.Tensor] = []
        zcur_rows: list[torch.Tensor] = []
        for concept in spec.erase:
            c_prompts = [tmpl.format(concept) for tmpl in templates]
            k_vec, z_cur = _gather_fc2_keys_and_zcur(backbone, fc2, layers[z_idx], c_prompts)
            ks_cols.append(k_vec)
            zcur_rows.append(z_cur)

        K = torch.stack(ks_cols, dim=1)  # [D_ff, C]
        z_cur_mat = torch.stack(zcur_rows, dim=0)  # [C, D_hidden]
        residual = ((z_star_mat - z_cur_mat) / float(len(active_layers) - idx)).T  # [D_hidden, C]

        upd = solve_emcid_normal_equations(
            cov_l,
            K,
            residual,
            mom2_weight=hp.mom2_weight,
        )
        w_orig_norm = float(fc2.weight.detach().to(torch.float64).norm().item())
        with torch.no_grad():
            fc2.weight.data.add_(upd.to(device=fc2.weight.device, dtype=fc2.weight.dtype))
        rel = float(upd.norm().item() / max(w_orig_norm, 1e-12))
        max_rel_edit = max(max_rel_edit, rel)
        edited_keys.append(f"{te_prefix}.encoder.layers.{layer_idx}.mlp.fc2.weight")

    wall_s = time.perf_counter() - t0
    logger.info(
        "EMCID edited %d text_encoder mlp.fc2 layers (%s) max_rel=%.6f",
        len(edited_keys),
        active_layers,
        max_rel_edit,
    )

    return {
        "edited": edited_keys,
        "metrics": {
            "active_layers": active_layers,
            "z_layer": z_idx,
            "n_concepts": len(spec.erase),
            "max_rel_edit": round(max_rel_edit, 6),
            "wall_s": round(wall_s, 4),
        },
    }
