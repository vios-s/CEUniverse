# MIT License — Copyright (c) 2026 CEUniverse authors
"""Receler (Reliable Concept Erasing via Lightweight Residual Erasers).

Clean-room reimplementation of Receler (Huang et al., ECCV 2024; upstream
``erase-eval/train_methods/train_receler.py``) attaching lightweight residual
``AdapterEraser`` hooks after ``attn2`` outputs without mutating UNet modules
or replacing ``BasicTransformerBlock`` classes.
"""
from __future__ import annotations

import logging
import math
import random
import time
from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import rollout_steps, sample_until_step
from ceu.ops.attention import capture_differentiable_attention
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.ops.targets import negative_guidance_target
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}


class HParams(BaseModel):
    """Hyperparameters matching Receler (``train_receler.py`` & ``utils.py``)."""

    rank: int = Field(default=128, ge=1)
    iterations: int = Field(default=500, ge=1)
    lr: float = Field(default=3e-4, gt=0.0)
    advrs_iters: int = Field(default=50, ge=1)
    advrs_lr: float = Field(default=0.1, gt=0.0)
    advrs_weight_decay: float = Field(default=0.1, ge=0.0)
    num_advrs_prompts: int = Field(default=16, ge=1)
    concept_reg_weight: float = Field(default=0.1, ge=0.0)
    mask_thres: float = Field(default=0.1, ge=0.0, le=1.0)
    ddim_steps: int = Field(default=50, ge=2)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    resolution: int | None = Field(default=None, ge=8)


class AdapterEraser(nn.Module):
    """Lightweight bottleneck residual eraser applied to cross-attention output."""

    def __init__(self, dim: int, mid_dim: int) -> None:
        super().__init__()
        self.down = nn.Linear(dim, mid_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(mid_dim, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.enabled = True
        self.capture_output = False
        self.last_output: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.up(self.act(self.down(hidden_states.to(self.down.weight.dtype))))
        if self.capture_output:
            self.last_output = out
        return out.to(hidden_states.dtype)


class RecelerEraserBank(nn.Module):
    """Hook-managed bank of ``AdapterEraser`` modules attached after each UNet ``attn2``."""

    def __init__(self, unet: nn.Module, *, rank: int = 128) -> None:
        super().__init__()
        self.erasers = nn.ModuleDict()
        self._handles: list[Any] = []
        self._mod_refs: list[tuple[str, nn.Module, AdapterEraser]] = []

        for name, mod in unet.named_modules():
            if name.endswith("attn2") and hasattr(mod, "to_out"):
                dim = int(mod.to_out[0].out_features)
                safe_key = name.replace(".", "_")
                eraser = AdapterEraser(dim, rank)
                self.erasers[safe_key] = eraser
                self._mod_refs.append((name, mod, eraser))

        if not self._mod_refs:
            raise RuntimeError("No attn2 modules found on UNet for Receler.")

    def attach(self) -> None:
        self.detach()
        for _name, mod, eraser in self._mod_refs:
            def _make_hook(e: AdapterEraser):
                def _hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                    if not e.enabled:
                        return out
                    if isinstance(out, tuple):
                        return (out[0] + e(out[0]), *out[1:])
                    return out + e(out)
                return _hook

            self._handles.append(mod.register_forward_hook(_make_hook(eraser)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @contextmanager
    def disabled(self) -> Iterator[None]:
        prev = [e.enabled for e in self.erasers.values()]
        for e in self.erasers.values():
            e.enabled = False
        try:
            yield
        finally:
            for e, p in zip(self.erasers.values(), prev):
                e.enabled = p

    @contextmanager
    def capturing(self) -> Iterator[dict[str, AdapterEraser]]:
        for e in self.erasers.values():
            e.capture_output = True
            e.last_output = None
        try:
            yield {name: eraser for name, _mod, eraser in self._mod_refs}
        finally:
            for e in self.erasers.values():
                e.capture_output = False


def block_prefix_name(layer_name: str) -> str:
    return layer_name.rsplit(".transformer_blocks", 1)[0]


def compute_receler_masks(
    attn_maps: dict[str, torch.Tensor],  # layer_name -> [B, H, Q, K]
    word_indices: list[int],
    thres: float,
) -> dict[str, torch.Tensor]:
    """Compute spatial attention localization masks ``{block_prefix: [B, res, res]}``."""
    name2res: dict[str, int] = {}
    spatial_maps_16: list[torch.Tensor] = []
    spatial_maps_all: list[torch.Tensor] = []

    idx_t = torch.tensor(word_indices, dtype=torch.long)
    for lname, probs in attn_maps.items():
        prefix = block_prefix_name(lname)
        attns = probs[..., idx_t.to(probs.device)].mean(dim=-1).mean(dim=1)  # [B, Q]
        q_len = attns.shape[-1]
        res = int(round(math.sqrt(q_len)))
        if res * res != q_len:
            continue
        name2res[prefix] = res
        grid = attns.view(attns.shape[0], res, res)
        spatial_maps_all.append(grid)
        if res == 16:
            spatial_maps_16.append(grid)

    if not spatial_maps_all:
        raise RuntimeError("Receler found no square spatial cross-attention maps.")

    chosen = spatial_maps_16 if spatial_maps_16 else [
        g for g in spatial_maps_all if g.shape[-1] == max(spatial_maps_all, key=lambda x: x.shape[-1]).shape[-1]
    ]
    attns_avg = torch.stack(chosen, dim=1).mean(dim=1)  # [B, h0, w0]
    amin = attns_avg.amin(dim=(1, 2), keepdim=True)
    amax = attns_avg.amax(dim=(1, 2), keepdim=True)
    norm_mask = (attns_avg - amin) / (amax - amin).clamp_min(1e-8)
    bin_mask = (norm_mask >= float(thres)).to(norm_mask.dtype)

    cached: dict[int, torch.Tensor] = {}
    ret: dict[str, torch.Tensor] = {}
    for prefix, res in name2res.items():
        if res not in cached:
            if bin_mask.shape[-1] == res:
                cached[res] = bin_mask
            else:
                cached[res] = F.interpolate(
                    bin_mask.unsqueeze(1), size=(res, res), mode="nearest"
                ).squeeze(1)
        ret[prefix] = cached[res]
    return ret


def compute_eraser_regularization(
    eraser_outs: dict[str, torch.Tensor],
    attn_masks: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute Concept-Localized Regularization outside target cross-attention masks."""
    total_reg = torch.tensor(0.0, device=next(iter(eraser_outs.values())).device)
    count = 0
    for ename, e_out in eraser_outs.items():
        prefix = block_prefix_name(ename)
        if prefix not in attn_masks:
            continue
        mask = attn_masks[prefix]  # [B, H, W]
        flip = (1.0 - mask).unsqueeze(1)  # [B, 1, H, W]
        b, q_or_c, dim_or_h = e_out.shape[:3]
        if e_out.ndim == 3:
            res = flip.shape[2]
            e_map = e_out.transpose(1, 2).view(b, dim_or_h, res, res)
        else:
            e_map = e_out
        masked_sq = ((e_map * flip) ** 2).mean(dim=1).sum()
        denom = flip.sum().clamp_min(1e-9)
        total_reg = total_reg + masked_sq / denom
        count += 1
    if count == 0:
        return total_reg
    return total_reg / float(count)


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute Receler adversarial + concept-localized residual eraser training."""
    if not spec.erase:
        raise ValueError("Receler requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    backbone.unet.eval()
    backbone.unet.requires_grad_(False)

    bank = RecelerEraserBank(backbone.unet, rank=hp.rank).to(backbone.device)
    bank.attach()

    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    lat_h, lat_w = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    with torch.no_grad():
        emb_0 = backbone.encode([""]).tokens
        emb_words = [backbone.encode([w]).tokens for w in spec.erase]
    seq_len, emb_dim = emb_0.shape[1], emb_0.shape[2]

    word_slots: list[tuple[list[int], int, int]] = []
    for w in spec.erase:
        ids = backbone.tokenizer.encode(w, add_special_tokens=False)
        t_len = max(1, len(ids))
        slot = min(1 + t_len, max(1, seq_len - 2))
        k_eff = min(hp.num_advrs_prompts, max(1, seq_len - 1 - slot))
        word_indices = [min(seq_len - 2, 1 + idx) for idx in range(t_len)]
        word_slots.append((word_indices, slot, k_eff))

    advrs_params = [
        nn.Parameter(
            torch.rand((1, hp.num_advrs_prompts, emb_dim), generator=gen, device=backbone.device)
        )
        for _ in spec.erase
    ]
    advrs_opts = [
        torch.optim.Adam([p], lr=hp.advrs_lr, weight_decay=hp.advrs_weight_decay) for p in advrs_params
    ]
    opt_erasers = torch.optim.Adam(bank.parameters(), lr=hp.lr)

    loss_history: list[float] = []
    logger.info(
        "Receler start | concepts=%s erasers=%d rank=%d iters=%d adv_iters=%d",
        spec.erase,
        len(bank.erasers),
        hp.rank,
        hp.iterations,
        hp.advrs_iters,
    )

    try:
        for _step in range(hp.iterations):
            w_idx = int(torch.randint(0, len(spec.erase), (1,), generator=gen, device=backbone.device).item())
            emb_p = emb_words[w_idx]
            word_indices, adv_slot, k_eff = word_slots[w_idx]

            t_enc = int(torch.randint(0, hp.ddim_steps, (1,), generator=gen, device=backbone.device).item())
            og_low = round((t_enc / float(hp.ddim_steps)) * num_train_steps)
            og_high = min(num_train_steps, max(og_low + 1, round(((t_enc + 1) / float(hp.ddim_steps)) * num_train_steps)))
            t_ddpm = torch.randint(og_low, og_high, (1,), generator=gen, device=backbone.device)
            start_code = torch.randn((1, in_channels, lat_h, lat_w), generator=gen, device=backbone.device, dtype=backbone.dtype)

            with torch.no_grad():
                z = sample_until_step(
                    backbone.unet,
                    scheduler,
                    start_code,
                    emb_0,
                    emb_p,
                    until=rollout_steps(t_enc, hp.ddim_steps),
                    ddim_steps=hp.ddim_steps,
                    guidance_scale=hp.start_guidance,
                )
                with bank.disabled():
                    e_0 = backbone.unet(z, t_ddpm, encoder_hidden_states=emb_0).sample
                    with capture_differentiable_attention(backbone.unet, cross_only=True) as attn_caps:
                        e_p = backbone.unet(z, t_ddpm, encoder_hidden_states=emb_p).sample
                    # Re-attach Receler hooks after capture_differentiable_attention restores processors
                    bank.attach()

            attn_masks = compute_receler_masks(attn_caps, word_indices, hp.mask_thres)

            # Inner adversarial soft prompt updates
            for inner_i in range(hp.advrs_iters):
                advrs_opts[w_idx].zero_grad(set_to_none=True)
                p_slice = advrs_params[w_idx][:, :k_eff, :].to(emb_p.dtype)
                emb_n_adv = torch.cat(
                    [emb_p[:, :adv_slot, :], p_slice, emb_p[:, adv_slot + k_eff :, :]], dim=1
                )
                e_n_adv = backbone.unet(z, t_ddpm, encoder_hidden_states=emb_n_adv).sample
                loss_adv = F.mse_loss(e_n_adv, e_p)
                loss_adv.backward()
                advrs_opts[w_idx].step()

                if inner_i == hp.advrs_iters - 1:
                    opt_erasers.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        emb_n_final = torch.cat(
                            [emb_p[:, :adv_slot, :], advrs_params[w_idx][:, :k_eff, :].to(emb_p.dtype), emb_p[:, adv_slot + k_eff :, :]],
                            dim=1,
                        )
                    with bank.capturing() as ref_erasers:
                        e_n = backbone.unet(z, t_ddpm, encoder_hidden_states=emb_n_final).sample
                        eraser_outs = {
                            name: er.last_output for name, er in ref_erasers.items() if er.last_output is not None
                        }
                    target_neg = negative_guidance_target(e_0, e_p, hp.negative_guidance)
                    loss_erase = F.mse_loss(e_n, target_neg)
                    loss_reg = compute_eraser_regularization(eraser_outs, attn_masks)
                    loss_total = loss_erase + float(hp.concept_reg_weight) * loss_reg
                    loss_total.backward()
                    opt_erasers.step()
                    loss_history.append(float(loss_total.detach().item()))

        bank.eval()
        lora_state = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}
        lora_config = {
            "method": "receler",
            "rank": hp.rank,
            "n_erasers": len(bank.erasers),
            "concepts": list(spec.erase),
        }
        setattr(backbone, "_receler_bank", bank)
    except Exception:
        bank.detach()
        raise

    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, [])
    wall_s = time.perf_counter() - t0
    return {
        "edited": [],
        "lora_state_dict": lora_state,
        "lora_config": lora_config,
        "metrics": {
            "n_lora_tensors": len(lora_state),
            "n_erasers": len(bank.erasers),
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
