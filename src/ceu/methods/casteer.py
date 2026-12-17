# MIT License — Copyright (c) 2026 CEUniverse authors
"""CASteer (Cross-Attention Steering for Controllable Concept Erasure), Gaintseva et al., arXiv:2503.09630, ICLR 2026.

Ported from github.com/Atmyre/CASteer @135912a: ``core/construct_prompts.py`` (prompt pairs),
``core/vector_dump.py`` and ``scripts/diffusion/estimate_steering_vectors.py`` (steering vectors), ``core/controller.py``
(``CrossAttentionOutputSteering.steer_with_clipping``) and ``core/diffusion_steering.py`` (hooks). The README states MIT;
the repository has no licence file.

No weight is edited. For every cross-attention layer, the steering vector is the normalised difference of the mean
output, over prompts and image tokens, for prompts with and without the concept. When sampling, the component of each
output token along that vector, if positive, is removed ``strength`` times from the conditional branch (Eq. 6).
The paper's SD 1.4 results use one vector per sampling step; the code's default and the SDXL results (vectors of
SDXL-Turbo, which is not ported) use the first step's vectors at every step.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": True,  # upstream's concept_neg: the prompts without the concept name the anchor instead
}

# The first 50 ImageNet classes of upstream's imagenet_classes.txt.
IMAGENET_50 = (
    "tench|goldfish|great white shark|tiger shark|hammerhead|electric ray|stingray|cock|hen|ostrich|brambling|goldfinch|"
    "house finch|junco|indigo bunting|robin|bulbul|jay|magpie|chickadee|water ouzel|kite|bald eagle|vulture|"
    "great grey owl|European fire salamander|common newt|eft|spotted salamander|axolotl|bullfrog|tree frog|tailed frog|"
    "loggerhead|leatherback turtle|mud turtle|terrapin|box turtle|banded gecko|common iguana|American chameleon|whiptail|"
    "agama|frilled lizard|alligator lizard|Gila monster|green lizard|African chameleon|Komodo dragon|African crocodile"
).split("|")
PEOPLE = ["a girl", "a boy", "two men", "two women", "two people", "a man", "a woman", "an old man", "an old woman",
          "boys", "girls", "men", "women", "group of people", "a human"]  # fmt: skip
SCENES = ["", "gloomy image", "zoomed in", "talking", "on the street", "in a strange pose", "realism",
          "colorful background", "on a beach", "playing guitar", "enjoying nature", "smiling",
          "in a futuristic spaceship", "with kittens"]  # fmt: skip


class HParams(BaseModel):
    """Paper settings for SD 1.4: strength 2, intermediate clipping, one vector per layer and sampling step."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["concrete", "style", "human-related"] = "concrete"
    num_prompts: int = Field(default=50, ge=1, le=50)  # concrete and style; human-related always uses 210 pairs
    strength: float = Field(default=2.0, ge=0.0)  # 2 reflects the component (Householder)
    intermediate_clipping: bool = True
    # Per-step vectors (paper, SD 1.4); False uses the first step's vectors at every step (code default, SDXL-Turbo).
    per_step: bool = True
    steps: int | None = Field(default=None, ge=1)  # sampling steps of the vector images; 50, or 30 on SDXL
    guidance_scale: float = 7.5  # diffusers' default, which upstream leaves unchanged


def prompt_pairs(concept: str, mode: str, num: int = 50, neg: str | None = None) -> tuple[list[str], list[str]]:
    """``get_prompts_concrete``, ``get_prompts_style`` and ``get_prompts_human_related``."""
    if mode == "human-related":
        bases, fmt = [f"{b} {c}" for b in PEOPLE for c in SCENES], "{}, {}"
    else:
        bases, fmt = IMAGENET_50[:num], "{} with {}" if mode == "concrete" else "{}, {} style"
    return [fmt.format(b, concept) for b in bases], [b if neg is None else fmt.format(b, neg) for b in bases]


def _timestep(args: tuple[Any, ...], kwargs: dict[str, Any]) -> float:
    t = args[1] if len(args) > 1 else kwargs["timestep"]
    return float(torch.as_tensor(t).flatten()[0])


@torch.no_grad()
def layer_means(
    backbone: Backbone, prompts: list[str], steps: int, guidance_scale: float
) -> tuple[list[float], list[list[torch.Tensor]]]:
    """Timestep of every UNet call and the mean conditional cross-attention output of every layer at that call,
    over prompts and image tokens. As upstream, each prompt is sampled with seed 0 and classifier-free guidance
    (rows [uncond, cond]), and calls are counted, not timesteps: PNDM evaluates one timestep twice."""
    layers = backbone.cross_attn_layers()
    sums: dict[tuple[int, int], torch.Tensor] = {}
    ts: dict[int, float] = {}
    state = {"call": -1}
    size = backbone.unet.config.sample_size * 2 ** (len(backbone.vae.config.block_out_channels) - 1)  # pipeline default

    def record(i: int) -> Any:
        def hook(_m: nn.Module, _i: Any, out: torch.Tensor) -> None:
            key = (state["call"], i)
            sums[key] = sums.get(key, 0) + out[out.shape[0] // 2 :].float().mean(dim=1).sum(dim=0)

        return hook

    handles = [m.register_forward_hook(record(i)) for i, m in enumerate(layers)]
    def count(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        state["call"] += 1
        ts[state["call"]] = _timestep(args, kwargs)

    handles.append(backbone.unet.register_forward_pre_hook(count, with_kwargs=True))
    try:
        for prompt in prompts:
            state["call"] = -1
            backbone.sample([prompt], [0], steps=steps, guidance_scale=guidance_scale, size=size)
    finally:
        for h in handles:
            h.remove()
    return [ts[c] for c in sorted(ts)], [[sums[c, i] / len(prompts) for i in range(len(layers))] for c in sorted(ts)]


def remove_hooks(backbone: Backbone) -> None:
    for handle in getattr(backbone, "_casteer_handles", ()):
        handle.remove()
    backbone._casteer_handles = ()


def attach(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Steer the conditional half of every cross-attention output with each concept's vectors in turn.

    Vectors are stored per UNet call of one image. A call uses the vectors of the same call if its timestep is the
    stored one (same scheduler and steps), else those of the nearest stored timestep. A call whose timestep is above
    the previous one starts a new image.
    """
    remove_hooks(backbone)
    strength, clip = float(cfg["strength"]), bool(cfg["intermediate_clipping"])
    layers = backbone.cross_attn_layers()
    stored_t = tensors["t"].float()
    vecs = [[tensors[f"sv.{c}.{i}"].to(backbone.device) for c in range(int(cfg["n_concepts"]))] for i in range(len(layers))]
    state = {"call": -1, "t": float("inf"), "step": 0}

    def pick(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        t = _timestep(args, kwargs)
        state["call"] = state["call"] + 1 if t <= state["t"] else 0
        state["t"], c = t, state["call"]
        same = c < len(stored_t) and abs(float(stored_t[c]) - t) < 1e-3
        state["step"] = c if same else int((stored_t - t).abs().argmin())

    def steer(per_concept: list[torch.Tensor]) -> Any:
        def hook(_m: nn.Module, _i: Any, out: torch.Tensor) -> torch.Tensor:
            cond = slice(out.shape[0] // 2, None) if out.shape[0] > 1 else slice(None)  # rows are [uncond, cond]
            x = out[cond].float()
            for b in per_concept:
                b = b[state["step"]]
                score = x @ b[:, None]
                x = x - strength * (score.clamp(min=0) if clip else score) * b
            out = out.clone()
            out[cond] = x.to(out.dtype)
            return out

        return hook

    handles = [m.register_forward_hook(steer(v)) for m, v in zip(layers, vecs)]
    backbone._casteer_handles = (backbone.unet.register_forward_pre_hook(pick, with_kwargs=True), *handles)


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    t0 = time.perf_counter()
    remove_hooks(backbone)
    steps = hp.steps or (30 if backbone.family == "sdxl_unet" else 50)
    tensors: dict[str, torch.Tensor] = {}
    for c, concept in enumerate(spec.erase):
        pos, neg = prompt_pairs(concept, hp.mode, hp.num_prompts, spec.anchor or None)
        logger.info("CASteer: %d prompt pairs for %r (%s), e.g. %r / %r", len(pos), concept, hp.mode, pos[0], neg[0])
        (ts, p_means), (_, n_means) = (layer_means(backbone, x, steps, hp.guidance_scale) for x in (pos, neg))
        n = len(ts) if hp.per_step else 1
        tensors["t"] = torch.tensor(ts[:n])
        for i in range(len(p_means[0])):
            d = torch.stack([p_means[c][i] - n_means[c][i] for c in range(n)])
            tensors[f"sv.{c}.{i}"] = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cfg = {"strength": hp.strength, "intermediate_clipping": hp.intermediate_clipping, "n_concepts": len(spec.erase)}
    attach(backbone, cfg, tensors)
    return {
        "edited": [],
        "hook_config": cfg,
        "hook_tensors": tensors,
        "metrics": {"n_layers": len(backbone.cross_attn_layers()), "n_steps": len(tensors["t"]), "wall_s": time.perf_counter() - t0},
    }
