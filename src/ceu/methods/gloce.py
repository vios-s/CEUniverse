# MIT License — Copyright (c) 2026 CEUniverse authors
"""GLoCE (Localized Concept Erasure via Training-Free Gated Low-Rank Adaptation).

Clean-room reimplementation of GLoCE (Lee et al., CVPR 2025, arXiv:2503.12356;
upstream ``Hyun1A/GLoCE`` & ``erase-eval/train_methods/train_gloce.py``)
completing the missing activation covariance collection hooks, fixing ``main``
``NotImplementedError``, and removing disk buffer caches.
"""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import build_candidate_pool
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching GLoCE (``train_gloce.py`` & ``utils.py``)."""

    scope: Literal["unet_ca_v", "unet_ca_out", "unet_ca_kv"] = "unet_ca_v"
    gate_rank: int = Field(default=1, ge=1)
    update_rank: int = Field(default=4, ge=1)
    degen_rank: int = Field(default=4, ge=1)
    alpha: float = Field(default=1.0, ge=0.0)
    eta: float = 1.0
    thresh: float = 1.5
    rollout_steps: int = Field(default=6, ge=2)
    start_timestep: int = Field(default=1, ge=0)
    end_timestep: int = Field(default=4, ge=1)
    apply_after_step: int = Field(default=0, ge=0)
    use_gate: bool = True
    skip_bos: bool = True
    max_anchors: int = Field(default=6, ge=2)
    resolution: int | None = Field(default=None, ge=8)


class SimpleSelectorOutProp(nn.Module):
    """Subspace similarity selector deciding per-concept gating magnitude."""

    def __init__(self, gate_rank: int, d_model: int, n_concepts: int = 1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.gate_rank = int(gate_rank)
        self.n_concepts = int(n_concepts)

        self.select_weight = nn.Parameter(torch.empty(n_concepts, d_model, gate_rank))
        self.select_mean_diff = nn.Parameter(torch.empty(n_concepts, d_model))
        nn.init.kaiming_uniform_(self.select_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.select_mean_diff, a=math.sqrt(5))
        with torch.no_grad():
            self.select_weight.div_(float(d_model**2))
            self.select_mean_diff.div_(float(d_model**2))
        self.register_buffer("imp_center", torch.zeros(n_concepts))
        self.register_buffer("imp_slope", torch.ones(n_concepts))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute active concept index ``[B, 1, T]`` and sigmoid gate ``[B, 1, T]``."""
        x_u = x.unsqueeze(1)  # [B, 1, T, D]
        x_diff = x_u - self.select_mean_diff[None, :, None, :]  # [B, N, T, D]
        x_norm = x_diff / x_diff.norm(dim=3, keepdim=True).clamp_min(1e-12)
        cont = torch.einsum("ndr,bntd->bntr", self.select_weight, x_norm) ** 2
        energy = cont.sum(dim=-1)  # [B, N, T]
        raw = torch.sigmoid(
            self.imp_slope[None, :, None] * (energy - self.imp_center[None, :, None])
        )
        scale, idx = raw.max(dim=1, keepdim=True)  # [B, 1, T]
        return idx, scale


class GLoCELayerOutProp(nn.Module):
    """Training-free gated low-rank output-space projection layer."""

    def __init__(
        self,
        gloce_name: str,
        org_module: nn.Linear,
        *,
        gate_rank: int = 1,
        update_rank: int = 4,
        degen_rank: int = 4,
        n_concepts: int = 1,
        eta: float = 1.0,
        apply_after_step: int = 0,
        use_gate: bool = True,
        skip_bos: bool = False,
    ) -> None:
        super().__init__()
        self.gloce_name = gloce_name
        # Keep reference inside a plain tuple so nn.Module never registers org_module weights
        self._org_ref: tuple[nn.Linear] = (org_module,)
        out_dim = int(org_module.out_features)
        self.out_dim = out_dim
        self.r_upd = min(int(update_rank), out_dim)
        self.r_deg = min(int(degen_rank), out_dim)
        self.r_gate = min(int(gate_rank), out_dim)
        self.eta = float(eta)
        self.apply_after_step = int(apply_after_step)
        self.use_gate = bool(use_gate)
        self.skip_bos = bool(skip_bos)

        self.lora_update = nn.Parameter(torch.zeros(n_concepts, out_dim, self.r_deg))
        self.lora_degen = nn.Parameter(torch.zeros(n_concepts, out_dim, self.r_deg))
        self.bias = nn.Parameter(torch.zeros(1, n_concepts, out_dim))
        self.debias = nn.Parameter(torch.zeros(1, n_concepts, out_dim))
        self.selector = SimpleSelectorOutProp(self.r_gate, out_dim, n_concepts=n_concepts)

        self.enabled = False
        self.t_counter = 0
        self._org_forward = org_module.forward

    def attach(self) -> None:
        self._org_ref[0].forward = self.forward

    def detach(self) -> None:
        self._org_ref[0].forward = self._org_forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._org_forward(x)
        if not self.enabled:
            return out
        self.t_counter += 1
        if self.t_counter <= self.apply_after_step:
            return out

        sel_idx, sel_scale = self.selector(out)
        s_flat = sel_idx.squeeze(1)  # [B, T]
        debias = self.debias.squeeze(0)[s_flat]
        x_debias = out - debias

        upd_mat = self.lora_update[s_flat]
        deg_mat = self.lora_degen[s_flat]
        mod_x = torch.einsum("btdh,btd->bth", upd_mat, x_debias)
        degen_up = torch.einsum("btdh,bth->btd", deg_mat, mod_x)
        bias = self.bias.squeeze(0)[s_flat]
        mod_out = self.eta * (bias + degen_up)

        gate = (
            sel_scale.permute(0, 2, 1)
            if self.use_gate
            else torch.ones_like(sel_scale.permute(0, 2, 1))
        )
        ret = (1.0 - gate) * out + gate * mod_out
        if self.skip_bos and out.ndim == 3 and out.shape[1] > 1:
            ret = torch.cat([out[:, :1, :], ret[:, 1:, :]], dim=1)
        return ret


def find_gloce_target_modules(
    unet: nn.Module, scope: Literal["unet_ca_v", "unet_ca_out", "unet_ca_kv"]
) -> list[tuple[str, nn.Linear]]:
    """Select target cross-attention Linear modules for GLoCE output-space steering."""
    out: list[tuple[str, nn.Linear]] = []
    for name, mod in unet.named_modules():
        if not isinstance(mod, nn.Linear) or "attn2" not in name:
            continue
        if scope == "unet_ca_v" and name.endswith("to_v"):
            out.append((name, mod))
        elif scope == "unet_ca_out" and "attn2.to_out.0" in name:
            out.append((name, mod))
        elif scope == "unet_ca_kv" and (name.endswith("to_k") or name.endswith("to_v")):
            out.append((name, mod))
    if not out:
        raise RuntimeError(f"No modules matched GLoCE scope {scope!r}.")
    return out


def compute_mean_cov(acts_nxd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean ``[1, D]`` and centered covariance ``[D, D]`` in float64."""
    x64 = acts_nxd.to(torch.float64)
    mean = x64.mean(dim=0, keepdim=True)
    centered = x64 - mean
    cov = (centered.T @ centered) / float(max(1, x64.shape[0]))
    return mean, cov


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


@torch.no_grad()
def _collect_layer_activations(
    backbone: Backbone,
    targets: list[tuple[str, nn.Linear]],
    prompts: list[str],
    scheduler: DDIMScheduler,
    *,
    rollout_steps: int,
    start_step: int,
    end_step: int,
    lat_hw: tuple[int, int],
    in_channels: int,
    generator: torch.Generator,
    skip_bos: bool = True,
) -> dict[str, torch.Tensor]:
    """Run short denoising sweeps capturing output vectors ``[N, D]`` for each target module."""
    buckets: dict[str, list[torch.Tensor]] = {n: [] for n, _ in targets}
    step_box = {"idx": 0}
    lo = max(0, min(start_step, rollout_steps - 1))
    hi = max(lo + 1, min(end_step, rollout_steps))

    handles: list[Any] = []
    for name, mod in targets:
        def _make_hook(k: str):
            def _hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                if lo <= step_box["idx"] < hi:
                    tok_out = out[:, 1:, :] if (skip_bos and out.ndim == 3 and out.shape[1] > 1) else out
                    buckets[k].append(tok_out.detach().reshape(-1, tok_out.shape[-1]).to(torch.float64).cpu())
            return _hook
        handles.append(mod.register_forward_hook(_make_hook(name)))

    try:
        scheduler.set_timesteps(rollout_steps, device=backbone.device)
        uncond = backbone.encode([""]).tokens
        for p in prompts:
            cond = backbone.encode([p]).tokens
            z = torch.randn((1, in_channels, lat_hw[0], lat_hw[1]), generator=generator, device=backbone.device, dtype=backbone.dtype) * scheduler.init_noise_sigma
            for s_idx, ts in enumerate(scheduler.timesteps[:hi]):
                step_box["idx"] = s_idx
                z_in = scheduler.scale_model_input(torch.cat([z, z], dim=0), ts)
                eps = backbone.unet(z_in, ts, encoder_hidden_states=torch.cat([uncond, cond], dim=0)).sample
                eu, ec = eps.chunk(2, dim=0)
                z = scheduler.step(eu + 3.0 * (ec - eu), ts, z).prev_sample
    finally:
        for h in handles:
            h.remove()

    return {k: torch.cat(v, dim=0) for k, v in buckets.items()}


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Run GLoCE training-free covariance SVD factorization & logistic gate calibration."""
    if not spec.erase:
        raise ValueError("GLoCE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    backbone.unet.eval()
    backbone.unet.requires_grad_(False)

    targets = find_gloce_target_modules(backbone.unet, hp.scope)
    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    lat_hw = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    anchor_str = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor[0] if spec.anchor else "")
    surrogate_prompt = anchor_str if anchor_str else "a photo"
    preserve_pool = build_candidate_pool(
        backbone, preserve=spec.preserve, max_vocab_scan=max(16, hp.max_anchors)
    )[: hp.max_anchors]

    acts_sur = _collect_layer_activations(
        backbone,
        targets,
        [surrogate_prompt],
        scheduler,
        rollout_steps=hp.rollout_steps,
        start_step=hp.start_timestep,
        end_step=hp.end_timestep,
        lat_hw=lat_hw,
        in_channels=in_channels,
        generator=gen,
        skip_bos=hp.skip_bos,
    )
    acts_tar = _collect_layer_activations(
        backbone,
        targets,
        list(spec.erase),
        scheduler,
        rollout_steps=hp.rollout_steps,
        start_step=hp.start_timestep,
        end_step=hp.end_timestep,
        lat_hw=lat_hw,
        in_channels=in_channels,
        generator=gen,
        skip_bos=hp.skip_bos,
    )
    acts_anc = _collect_layer_activations(
        backbone,
        targets,
        preserve_pool,
        scheduler,
        rollout_steps=hp.rollout_steps,
        start_step=hp.start_timestep,
        end_step=hp.end_timestep,
        lat_hw=lat_hw,
        in_channels=in_channels,
        generator=gen,
        skip_bos=hp.skip_bos,
    )

    layers = nn.ModuleList()
    with torch.no_grad():
        for name, mod in targets:
            layer = GLoCELayerOutProp(
                f"lora_gloce_{name}".replace(".", "_"),
                mod,
                gate_rank=hp.gate_rank,
                update_rank=hp.update_rank,
                degen_rank=hp.degen_rank,
                n_concepts=1,
                eta=hp.eta,
                apply_after_step=hp.apply_after_step,
                use_gate=hp.use_gate,
                skip_bos=hp.skip_bos,
            )
            mean_sur, cov_sur = compute_mean_cov(acts_sur[name])
            mean_tar, cov_tar = compute_mean_cov(acts_tar[name])
            mean_anc, _cov_anc = compute_mean_cov(acts_anc[name])

            _, _, vh_sur = torch.linalg.svd(cov_sur, full_matrices=False)
            _, _, vh_tar = torch.linalg.svd(cov_tar, full_matrices=False)
            vh_s = vh_sur[: layer.r_deg]
            vh_u = vh_tar[: layer.r_upd]
            eye_d = torch.eye(layer.out_dim, dtype=torch.float64)
            upd_w = (vh_s @ (eye_d - vh_u.T @ vh_u)).T

            layer.lora_degen.data.copy_(vh_s.T.unsqueeze(0).to(dtype=layer.lora_degen.dtype))
            layer.lora_update.data.copy_(upd_w.unsqueeze(0).to(dtype=layer.lora_update.dtype))
            layer.bias.data.copy_(mean_sur.unsqueeze(0).to(dtype=layer.bias.dtype))
            layer.debias.data.copy_(mean_tar.unsqueeze(0).to(dtype=layer.debias.dtype))

            # Relative discriminative gate basis: cov_rel = cov_tar + (mean_tar - mean_anc)^T (mean_tar - mean_anc)
            rel_mean = mean_tar - mean_anc
            cov_rel = cov_tar + rel_mean.T @ rel_mean
            _, _, vh_rel = torch.linalg.svd(cov_rel, full_matrices=False)
            vh_g = vh_rel[: layer.r_gate]

            # Calibrate logistic threshold & slope on anchor vs target activations
            anc_diff = acts_anc[name] - rel_mean
            anc_norm = anc_diff / anc_diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            anc_scores = ((anc_norm @ vh_g.T) ** 2).sum(dim=-1)
            tar_diff = acts_tar[name] - rel_mean
            tar_norm = tar_diff / tar_diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            tar_scores = ((tar_norm @ vh_g.T) ** 2).sum(dim=-1)
            anc_mean_score = anc_scores.mean()
            anc_std_score = anc_scores.std().clamp_min(1e-6)
            tar_mean_score = tar_scores.mean()
            if float(tar_mean_score.item()) > float(anc_mean_score.item()):
                alpha_t = min(max(float(hp.thresh) / 3.0, 0.1), 0.9)
                imp_center = (1.0 - alpha_t) * anc_mean_score + alpha_t * tar_mean_score
            else:
                imp_center = anc_mean_score + float(hp.thresh) * anc_std_score
            c_right = math.log(0.99 / 0.01)
            gap = max(float((tar_mean_score - imp_center).abs().item()), float(anc_std_score.item()), 1e-2)
            imp_slope = min(50.0, c_right / gap)

            layer.selector.select_weight.data.copy_(vh_g.T.unsqueeze(0).to(dtype=layer.selector.select_weight.dtype))
            layer.selector.select_mean_diff.data.copy_(rel_mean.to(dtype=layer.selector.select_mean_diff.dtype))
            layer.selector.imp_center.fill_(float(imp_center.item()))
            layer.selector.imp_slope.fill_(float(imp_slope))

            layer.enabled = True
            layer.attach()
            layers.append(layer)

    layers.to(backbone.device)
    lora_state = {k: v.detach().cpu().clone() for k, v in layers.state_dict().items()}
    lora_config = {
        "method": "gloce",
        "scope": hp.scope,
        "gate_rank": hp.gate_rank,
        "update_rank": hp.update_rank,
        "degen_rank": hp.degen_rank,
        "eta": hp.eta,
        "apply_after_step": hp.apply_after_step,
        "use_gate": hp.use_gate,
        "skip_bos": hp.skip_bos,
        "n_layers": len(layers),
        "concepts": list(spec.erase),
    }
    setattr(backbone, "_gloce_layers", layers)

    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, [])
    wall_s = time.perf_counter() - t0
    logger.info("GLoCE ready | concepts=%s layers=%d scope=%s", spec.erase, len(layers), hp.scope)

    return {
        "edited": [],
        "lora_state_dict": lora_state,
        "lora_config": lora_config,
        "metrics": {
            "n_lora_tensors": len(lora_state),
            "n_gloce_layers": len(layers),
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
