# MIT License — Copyright (c) 2026 CEUniverse authors
"""MCE (Minimalist Concept Erasure via Neuron/FFN Hook Pruning Masks).

Clean-room reimplementation of MCE (Zhang et al., ICML 2025, arXiv:2507.13386;
upstream ``YaNgZhAnG-V5/minimalist_concept_erasure`` &
``erase-eval-upstream/train_methods/mce_models/hooks``) implementing learnable
Hard-Concrete / Sigmoid neuron pruning hooks over UNet FFN/attention linear
layers with global/local binarization as an ``inference_hook`` plugin.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone
from ceu.methods.eap import sample_until_step
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.ops.targets import negative_guidance_target
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching MCE (``train_mce.py`` & ``hooks/linear_layer.py``)."""

    target_suffixes: list[str] = Field(default_factory=lambda: ["ff.net.2", "attn2.to_out.0"])
    masking: Literal["hard_discrete", "sigmoid"] = "hard_discrete"
    init_lambda: float = 3.0
    steps: int = Field(default=50, ge=1)
    lr: float = Field(default=0.5, gt=0.0)
    beta_retain: float = Field(default=0.1, ge=0.0)
    reg_alpha: float = Field(default=0.4, ge=0.0)
    epsilon_noise: float = Field(default=0.0, ge=0.0)
    hc_beta: float = Field(default=0.83, gt=0.0)
    hc_eta: float = 1.1
    hc_gamma: float = -0.1
    binarize: bool = True
    binarize_scope: Literal["global", "local"] = "global"
    keep_ratio: float = Field(default=0.95, gt=0.0, le=1.0)
    ddim_steps: int = Field(default=20, ge=2)
    start_guidance: float = 3.0
    negative_guidance: float = 1.0
    resolution: int | None = Field(default=None, ge=8)


def hard_concrete_mask(
    logits: torch.Tensor,
    *,
    beta: float = 0.83,
    eta: float = 1.1,
    gamma: float = -0.1,
    eps: float = 1e-8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stretched Hard-Concrete stochastic gate in ``[0, 1]`` (``base.py:13-23``)."""
    u = torch.rand(logits.shape, generator=generator, device=logits.device, dtype=logits.dtype)
    s = torch.sigmoid((torch.log(u + eps) - torch.log(1.0 - u + eps) + logits) / float(beta))
    s = s * (float(eta) - float(gamma)) + float(gamma)
    return s.clamp(0.0, 1.0)


def binarize_masks(
    lambs: list[torch.Tensor],
    *,
    scope: Literal["global", "local"] = "global",
    keep_ratio: float = 0.95,
) -> list[torch.Tensor]:
    """Keep top ``keep_ratio`` neuron logits active as ``{0.0, 1.0}`` binary masks."""
    if scope == "local":
        out_masks: list[torch.Tensor] = []
        for lamb in lambs:
            n = lamb.numel()
            k_act = max(1, min(n, int(n * float(keep_ratio))))
            sorted_vals, sorted_idx = torch.sort(lamb.detach().flatten(), descending=True, stable=True)
            mask = torch.zeros_like(sorted_vals)
            mask[sorted_idx[:k_act]] = 1.0
            out_masks.append(mask.view_as(lamb))
        return out_masks

    all_vals = torch.cat([l.detach().flatten() for l in lambs])
    n_tot = all_vals.numel()
    k_tot = max(1, min(n_tot, int(n_tot * float(keep_ratio))))
    _sorted, s_idx = torch.sort(all_vals, descending=True, stable=True)
    global_mask = torch.zeros_like(all_vals)
    global_mask[s_idx[:k_tot]] = 1.0
    res: list[torch.Tensor] = []
    pos = 0
    for lamb in lambs:
        sz = lamb.numel()
        res.append(global_mask[pos : pos + sz].view_as(lamb))
        pos += sz
    return res


class MCEHookBank(nn.Module):
    """Per-neuron forward-hook pruning mask bank on UNet Linear layers."""

    def __init__(
        self,
        unet: nn.Module,
        *,
        target_suffixes: list[str],
        init_lambda: float = 3.0,
        masking: Literal["hard_discrete", "sigmoid"] = "hard_discrete",
        epsilon_noise: float = 0.0,
        hc_beta: float = 0.83,
        hc_eta: float = 1.1,
        hc_gamma: float = -0.1,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.masking = masking
        self.epsilon_noise = float(epsilon_noise)
        self.hc_beta = float(hc_beta)
        self.hc_eta = float(hc_eta)
        self.hc_gamma = float(hc_gamma)
        self.generator = generator

        self.lambs = nn.ParameterList()
        self.layer_names: list[str] = []
        self._targets: list[nn.Module] = []
        self._handles: list[Any] = []
        self.binary_masks: list[torch.Tensor] | None = None
        self.eval_mode = False

        for name, mod in unet.named_modules():
            if isinstance(mod, nn.Linear) and any(name.endswith(sfx) for sfx in target_suffixes):
                lamb = nn.Parameter(
                    torch.full((int(mod.out_features),), float(init_lambda), dtype=torch.float32)
                )
                self.lambs.append(lamb)
                self.layer_names.append(name)
                self._targets.append(mod)

        if not self.lambs:
            raise RuntimeError(f"No UNet Linear layers matched MCE suffixes {target_suffixes!r}.")

    def attach(self) -> None:
        self.detach()
        for idx, mod in enumerate(self._targets):
            def _make_hook(layer_idx: int):
                def _hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                    if self.eval_mode and self.binary_masks is not None:
                        m_vec = self.binary_masks[layer_idx].to(device=out.device, dtype=out.dtype)
                    else:
                        lamb = self.lambs[layer_idx].to(device=out.device, dtype=out.dtype)
                        if self.masking == "hard_discrete" and not self.eval_mode:
                            m_vec = hard_concrete_mask(
                                lamb,
                                beta=self.hc_beta,
                                eta=self.hc_eta,
                                gamma=self.hc_gamma,
                                generator=self.generator,
                            )
                        else:
                            m_vec = torch.sigmoid(lamb)
                    shape = [1] * (out.ndim - 1) + [m_vec.numel()]
                    m_view = m_vec.view(*shape)
                    masked = out * m_view
                    if self.epsilon_noise > 0:
                        noise = torch.randn(out.shape, generator=self.generator, device=out.device, dtype=out.dtype)
                        masked = masked + noise * self.epsilon_noise * (1.0 - m_view)
                    return masked.to(out.dtype)
                return _hook

            self._handles.append(mod.register_forward_hook(_make_hook(idx)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Optimize per-neuron pruning gates with frozen UNet & export hook masks."""
    if not spec.erase:
        raise ValueError("MCE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    backbone.unet.eval()
    backbone.unet.requires_grad_(False)

    bank = MCEHookBank(
        backbone.unet,
        target_suffixes=hp.target_suffixes,
        init_lambda=hp.init_lambda,
        masking=hp.masking,
        epsilon_noise=hp.epsilon_noise,
        hc_beta=hp.hc_beta,
        hc_eta=hp.hc_eta,
        hc_gamma=hp.hc_gamma,
        generator=gen,
    ).to(backbone.device)

    scheduler = DDIMScheduler.from_config(backbone.scheduler.config)
    num_train_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    lat_hw = _latent_hw(backbone, hp.resolution)
    in_channels = int(getattr(backbone.unet.config, "in_channels", 4))

    anchor_str = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor[0] if spec.anchor else "")
    preserve_list = list(spec.preserve) if spec.preserve else ["a photo of a tree"]
    with torch.no_grad():
        emb_0 = backbone.encode([anchor_str]).tokens
        emb_erase = [backbone.encode([w]).tokens for w in spec.erase]
        emb_retain = [backbone.encode([p]).tokens for p in preserve_list]

    optimizer = torch.optim.AdamW(bank.parameters(), lr=hp.lr)
    loss_history: list[float] = []

    logger.info(
        "MCE start | concepts=%s hook_layers=%d steps=%d masking=%s",
        spec.erase,
        len(bank.layer_names),
        hp.steps,
        hp.masking,
    )

    try:
        for _step in range(hp.steps):
            optimizer.zero_grad(set_to_none=True)
            e_idx = int(torch.randint(0, len(emb_erase), (1,), generator=gen, device=backbone.device).item())
            r_idx = int(torch.randint(0, len(emb_retain), (1,), generator=gen, device=backbone.device).item())
            emb_p = emb_erase[e_idx]
            emb_r = emb_retain[r_idx]

            t_enc = int(torch.randint(0, hp.ddim_steps, (1,), generator=gen, device=backbone.device).item())
            og_lo = round((t_enc / float(hp.ddim_steps)) * num_train_steps)
            og_hi = min(num_train_steps, max(og_lo + 1, round(((t_enc + 1) / float(hp.ddim_steps)) * num_train_steps)))
            t_ddpm = torch.randint(og_lo, og_hi, (1,), generator=gen, device=backbone.device)
            code = torch.randn((1, in_channels, lat_hw[0], lat_hw[1]), generator=gen, device=backbone.device, dtype=backbone.dtype)

            # Original teacher targets without hooks attached
            bank.detach()
            with torch.no_grad():
                z_e = sample_until_step(
                    backbone.unet, scheduler, code, emb_0, emb_p, until=t_enc, ddim_steps=hp.ddim_steps, guidance_scale=hp.start_guidance
                )
                z_r = sample_until_step(
                    backbone.unet, scheduler, code, emb_0, emb_r, until=t_enc, ddim_steps=hp.ddim_steps, guidance_scale=hp.start_guidance
                )
                e_0 = backbone.unet(z_e, t_ddpm, encoder_hidden_states=emb_0).sample
                e_p = backbone.unet(z_e, t_ddpm, encoder_hidden_states=emb_p).sample
                e_r_orig = backbone.unet(z_r, t_ddpm, encoder_hidden_states=emb_r).sample

            # Masked student forward with hooks attached
            bank.attach()
            e_e_masked = backbone.unet(z_e, t_ddpm, encoder_hidden_states=emb_p).sample
            e_r_masked = backbone.unet(z_r, t_ddpm, encoder_hidden_states=emb_r).sample

            erase_l = F.mse_loss(e_e_masked, negative_guidance_target(e_0, e_p, hp.negative_guidance))
            retain_l = float(hp.beta_retain) * F.mse_loss(e_r_masked, e_r_orig)
            sparse_l = float(hp.reg_alpha) * torch.stack([torch.sigmoid(l).mean() for l in bank.lambs]).mean()
            total = erase_l + retain_l + sparse_l
            total.backward()
            optimizer.step()
            loss_history.append(float(total.detach().item()))

        bank.eval_mode = True
        if hp.binarize:
            bank.binary_masks = binarize_masks(
                list(bank.lambs), scope=hp.binarize_scope, keep_ratio=hp.keep_ratio
            )
            mask_tensors = {
                n.replace(".", "_"): m.detach().cpu().clone()
                for n, m in zip(bank.layer_names, bank.binary_masks)
            }
            sparsity = 1.0 - float(
                sum(float(m.sum().item()) for m in bank.binary_masks)
                / max(1, sum(m.numel() for m in bank.binary_masks))
            )
        else:
            mask_tensors = {
                n.replace(".", "_"): torch.sigmoid(l).detach().cpu().clone()
                for n, l in zip(bank.layer_names, bank.lambs)
            }
            sparsity = float(
                sum(float((torch.sigmoid(l) < 0.5).sum().item()) for l in bank.lambs)
                / max(1, sum(l.numel() for l in bank.lambs))
            )
        setattr(backbone, "_mce_hook_bank", bank)
    except Exception:
        bank.detach()
        raise

    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, [])
    wall_s = time.perf_counter() - t0
    return {
        "edited": [],
        "hook_config": {
            "method": "mce",
            "masking": hp.masking,
            "binarized": hp.binarize,
            "binarize_scope": hp.binarize_scope,
            "keep_ratio": hp.keep_ratio,
            "layers": bank.layer_names,
        },
        "hook_tensors": mask_tensors,
        "metrics": {
            "n_hook_layers": len(bank.layer_names),
            "n_hook_tensors": len(mask_tensors),
            "pruned_sparsity": round(sparsity, 6),
            "loss_initial": loss_history[0],
            "loss_final": loss_history[-1],
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
