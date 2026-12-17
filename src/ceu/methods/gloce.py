# MIT License — Copyright (c) 2026 CEUniverse authors
"""GLoCE (Localized Concept Erasure via Training-Free Gated Low-Rank Adaptation).

Ported from the authors' code: ``Hyun1A/GLoCE`` at c7615cc899f9ebae0635c226de40798c421fc864 (Lee et al., CVPR 2025,
arXiv:2503.12356), files ``update/update_gloce.py``, ``src/engine/gloce_register_buffer.py``,
``src/engine/gloce_util.py``, ``src/engine/train_util.py`` (``embedding2img``), ``src/models/gloce.py`` and
``generate/generate_by_gloce.py``. Upstream states no licence; permission from the authors is pending.

Run inputs, in upstream's words: ``erase`` = target concepts (one module each), ``anchor`` = mapping concept
("neutral"), ``preserve`` = pool of which the ``n_anchor_concepts`` most similar to the target calibrate the gate.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import LMSDiscreteScheduler
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ceu.backbones.base import Backbone
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}
FAMILIES = {"sd_unet"}

_STEPS = 50  # embedding2img: ddim_steps
_GUIDANCE = 7.5
_N_TOKENS = 8  # tokens compared when choosing anchors (--n_tokens in every script)


class HParams(BaseModel):
    """Defaults of the authors' nudity script (``shell_scripts/explicit/update_gloce.sh`` and its configs)."""

    model_config = ConfigDict(extra="forbid")

    gate_rank: int = Field(default=1, ge=1)
    update_rank: int = Field(default=16, ge=1)
    degen_rank: int = Field(default=2, ge=1)
    eta: float = 5.0
    thresh: float = Field(default=1.5, gt=0.0)
    # Steps st < i <= end of a 50-step run are measured; the erasure starts at the same step.
    st_timestep: int = Field(default=5, ge=0)
    end_timestep: int = Field(default=20, ge=1)
    n_generation_per_concept: int = Field(default=8, ge=1)
    n_anchor_concepts: int = Field(default=2, ge=1)
    gate_concept: str = "a person"
    prompt_template: str = "{}"

    @model_validator(mode="after")
    def _check(self) -> HParams:
        if not self.st_timestep + 1 < min(self.end_timestep + 1, _STEPS):
            raise ValueError("st_timestep must be below end_timestep and below 49")
        if "{}" not in self.prompt_template:
            raise ValueError("prompt_template needs a '{}'")
        return self


def target_modules(unet: nn.Module) -> dict[str, nn.Linear]:
    """Upstream's ``unet_ca_out``: the output projection of every cross-attention."""
    return {n: m for n, m in unet.named_modules() if isinstance(m, nn.Linear) and "attn2.to_out" in n}


def first_active_timestep(st_step: int) -> int:
    """Timestep of UNet call ``st_step`` (from 0) in upstream's 50-step PNDM generation: 981, 961, 961, 941, 921, 901...

    Upstream counts UNet calls, which only means the same noise level at 50 PNDM steps. Comparing timesteps gives the
    same calls there, scales to other step counts, and needs no counter that has to be reset for every image.
    """
    return 1000 if st_step == 0 else 1001 - 20 * max(st_step, 2)


def gated_output(y: torch.Tensor, p: dict[str, torch.Tensor], eta: float, active: torch.Tensor) -> torch.Tensor:
    """``GLoCELayerOutProp.forward`` after the original layer. ``y`` is [B, T, D], the first axis of ``p`` is the concept.

    Computed in float32 as upstream: the gate slope is about 3000, so half precision would blur the threshold.
    """
    dtype, y = y.dtype, y.float()
    diff = y.unsqueeze(1) - p["select_mean_diff"][None, :, None]  # BxNxTxD
    diff = diff / diff.norm(dim=3, keepdim=True)
    cont = (torch.einsum("nds,bntd->bnts", p["select_weight"], diff) ** 2).sum(dim=-1)
    scale = torch.sigmoid(p["imp_slope"][None, :, None] * (cont - p["imp_center"][None, :, None]))
    scale, idx = scale.max(dim=1)  # BxT: every token is handled by its most active concept
    mod = torch.einsum("btdh,btd->bth", p["lora_update"][idx], y - p["debias"][idx])
    mod = eta * (p["bias"][idx] + torch.einsum("btdh,bth->btd", p["lora_degen"][idx], mod))
    scale = scale.unsqueeze(-1) * active
    return ((1 - scale) * y + scale * mod).to(dtype)


def attach(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Add the erasure to the UNet, replacing one that is already there. Also used to reload a saved run."""
    for handle in getattr(backbone, "_gloce_handles", []):
        handle.remove()
    eta, t_start = float(cfg["eta"]), first_active_timestep(int(cfg["st_timestep"]))
    state: dict[str, torch.Tensor] = {}

    def remember_timestep(_m: nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
        t = torch.as_tensor(kwargs["timestep"] if "timestep" in kwargs else args[1], device=backbone.device)
        state["active"] = (t.reshape(-1, 1, 1) <= t_start).float()

    handles = [backbone.unet.register_forward_pre_hook(remember_timestep, with_kwargs=True)]
    for name, module in target_modules(backbone.unet).items():
        params = {
            k.removeprefix(f"{name}."): v.to(backbone.device).float()
            for k, v in tensors.items()
            if k.startswith(f"{name}.")
        }
        handles.append(module.register_forward_hook(lambda _m, _a, y, p=params: gated_output(y, p, eta, state["active"])))
    backbone._gloce_handles = handles  # type: ignore[attr-defined]


@torch.no_grad()
def _measure(backbone: Backbone, prompt: str, hp: HParams, visit: Callable[[str, torch.Tensor], None]) -> None:
    """``get_registered_buffer``: generate with the unedited model and pass on each layer's prompt-conditioned output."""
    measuring = False

    def hook(name: str) -> Callable[..., None]:
        def forward_hook(_m: nn.Module, _a: Any, output: torch.Tensor) -> None:
            if measuring:
                visit(name, output[output.shape[0] // 2 :].float())

        return forward_hook

    unet = backbone.unet
    handles = [m.register_forward_hook(hook(n)) for n, m in target_modules(unet).items()]
    cond = torch.cat([backbone.encode([""]).tokens, backbone.encode([prompt]).tokens])
    shape = (1, unet.config.in_channels, unet.config.sample_size, unet.config.sample_size)
    try:
        for seed in range(hp.n_generation_per_concept):  # fixed seeds as upstream, whatever spec.seed is
            sched = LMSDiscreteScheduler(
                beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000
            )
            sched.set_timesteps(_STEPS)
            gen = torch.Generator(backbone.device).manual_seed(seed)
            x = torch.randn(shape, generator=gen, device=backbone.device) * sched.init_noise_sigma
            for i, t in enumerate(sched.timesteps[: hp.end_timestep + 1]):
                measuring = i > hp.st_timestep
                x_in = sched.scale_model_input(torch.cat([x] * 2), t).to(backbone.dtype)
                eps_u, eps_c = unet(x_in, t.to(backbone.device), encoder_hidden_states=cond).sample.chunk(2)
                x = sched.step(eps_u + _GUIDANCE * (eps_c - eps_u), t, x).prev_sample
    finally:
        for handle in handles:
            handle.remove()


def _pooled_tokens(data: torch.Tensor) -> torch.Tensor:
    """[B, T, D] tokens plus their 2x, 4x and 8x average-pooled versions, as one [N, D] list."""
    b, t, d = data.shape
    side = int(t**0.5)
    maps = [data.transpose(-1, -2).reshape(b, d, side, side)]
    for _ in range(3):
        if side < 2:  # only in tiny test models: the smallest SD 1.x map is 8x8
            break
        side //= 2
        maps.append(F.avg_pool2d(maps[-1], kernel_size=2, stride=2))
    return torch.cat([m.reshape(b, d, -1).transpose(-1, -2).reshape(-1, d) for m in maps])


def concept_statistics(backbone: Backbone, prompt: str, hp: HParams) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Mean [1, D] and covariance [D, D] of each layer, from running sums: no activation is stored."""
    sums: dict[str, list[Any]] = {}

    def visit(name: str, data: torch.Tensor) -> None:
        x = _pooled_tokens(data)
        s = sums.setdefault(name, [0, 0.0, 0.0])
        s[0] += x.shape[0]
        s[1] = s[1] + x.sum(dim=0, keepdim=True)
        s[2] = s[2] + x.T @ x

    _measure(backbone, prompt, hp, visit)
    return {k: (m / n, xx / n - (m / n).T @ (m / n)) for k, (n, m, xx) in sums.items()}


def gate_scores(
    backbone: Backbone, prompt: str, hp: HParams, basis: dict[str, torch.Tensor], gate_mean: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Highest gate score over the image tokens, [concept, forward pass]. ``basis`` holds [concept, D, gate_rank]."""
    scores: dict[str, list[torch.Tensor]] = {}

    def visit(name: str, data: torch.Tensor) -> None:
        diff = data.reshape(-1, data.shape[-1]) - gate_mean[name]
        diff = diff / diff.norm(dim=1, keepdim=True)
        energy = ((diff @ basis[name]) ** 2).sum(dim=-1)
        scores.setdefault(name, []).append(energy.max(dim=1).values)

    _measure(backbone, prompt, hp, visit)
    return {k: torch.stack(v, dim=1) for k, v in scores.items()}


@torch.no_grad()
def select_anchors(backbone: Backbone, target: str, pool: list[str], hp: HParams) -> list[str]:
    """The pool entries closest to the target in text-embedding cosine similarity, without the target itself."""
    pool = [w.lower() for w in pool if target.lower() not in w.lower()]

    def embed(words: list[str]) -> torch.Tensor:
        e = backbone.encode([hp.prompt_template.replace("{}", w) for w in words]).tokens
        return (e / e.norm(dim=-1, keepdim=True))[:, 1 : 1 + _N_TOKENS]

    if len(pool) < hp.n_anchor_concepts:
        raise ValueError(f"GLoCE needs {hp.n_anchor_concepts} preserve concepts that do not contain {target!r}, got {len(pool)}.")
    e_target = embed([target])[0]
    sims = torch.cat([(embed(pool[i : i + 100]) * e_target).sum(dim=-1).mean(dim=1) for i in range(0, len(pool), 100)])
    return [pool[i] for i in sims.sort().indices.tolist()[-hp.n_anchor_concepts :]]


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """``update_gloce.py`` for every target, then ``generate_by_gloce.py``'s merge into one gated layer."""
    t0 = time.perf_counter()
    mapping = [spec.anchor] if isinstance(spec.anchor, str) else list(spec.anchor)
    if len(mapping) != 1 or not mapping[0].strip():
        raise ValueError("GLoCE needs exactly one anchor: the concept that the erased one is mapped to.")

    for handle in getattr(backbone, "_gloce_handles", []):
        handle.remove()
    before = snapshot_parameters_cpu(backbone)
    backbone.unet.eval().requires_grad_(False)
    anchors = [select_anchors(backbone, c, spec.preserve, hp) for c in spec.erase]
    logger.info("GLoCE anchors: %s", dict(zip(spec.erase, anchors)))

    def statistics(concept: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return concept_statistics(backbone, hp.prompt_template.replace("{}", concept), hp)

    stats_map = statistics(mapping[0])
    stats_gate = stats_map if hp.gate_concept == mapping[0] else statistics(hp.gate_concept)
    names = list(stats_map)
    v_map = {k: torch.linalg.svd(stats_map[k][1], full_matrices=False).Vh[: hp.degen_rank] for k in names}

    parts: dict[str, list[torch.Tensor]] = {}
    for i, concept in enumerate(spec.erase):
        stats_tar = statistics(concept)
        for k in names:
            mean, cov = stats_tar[k]
            v_tar = torch.linalg.svd(cov, full_matrices=False).Vh[: hp.update_rank]
            rel = mean - stats_gate[k][0]
            v_gate = torch.linalg.svd(cov + rel.T @ rel, full_matrices=False).Vh[: hp.gate_rank]
            eye = torch.eye(cov.shape[0], device=cov.device)
            for key, value in {
                "lora_degen": v_map[k].T,
                "lora_update": (v_map[k] @ (eye - v_tar.T @ v_tar)).T,
                "bias": stats_map[k][0][0],
                "debias": mean[0],
                "select_weight": v_gate.T,
                "select_mean_diff": stats_gate[k][0][0],
            }.items():
                parts.setdefault(f"{k}.{key}", []).append(value)
        logger.info("GLoCE measured target %d/%d: %s", i + 1, len(spec.erase), concept)
    tensors = {k: torch.stack(v) for k, v in parts.items()}

    # One pass per distinct anchor scores it for all targets at once.
    basis = {k: tensors[f"{k}.select_weight"] for k in names}
    gate_mean = {k: stats_gate[k][0] for k in names}
    scores = {
        a: gate_scores(backbone, hp.prompt_template.replace("{}", a), hp, basis, gate_mean)
        for a in dict.fromkeys(a for chosen in anchors for a in chosen)
    }
    for k in names:
        stacks = [torch.cat([scores[a][k][i] for a in chosen]) for i, chosen in enumerate(anchors)]
        tensors[f"{k}.imp_center"] = torch.stack([s.mean() + hp.thresh * s.std() for s in stacks])
        tensors[f"{k}.imp_slope"] = torch.full_like(tensors[f"{k}.imp_center"], math.log(99.0) / (0.001 * hp.thresh))

    config = {"method": "gloce", "eta": hp.eta, "st_timestep": hp.st_timestep, "concepts": list(spec.erase), "anchors": anchors}
    attach(backbone, config, tensors)
    return {
        "edited": [],
        "lora_state_dict": tensors,
        "lora_config": config,
        "metrics": {
            "n_lora_tensors": len(tensors),
            "n_gloce_layers": len(names),
            "wall_s": round(time.perf_counter() - t0, 4),
            **summarize_parameter_edits(before, backbone, []),
        },
    }
