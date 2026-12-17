# MIT License — Copyright (c) 2026 CEUniverse authors
"""Mosaic (Compositional Multi-Concept Erasure via Vector Field Blending), Ko et al., arXiv:2605.25574.

Ported from github.com/kojunseok0217/Mosaic @4050c72: ``mosaic_runner/run_mosaic_flux.py`` (``run_mosaic``,
``normalize_quantile``). Upstream states no licence; permission from the authors is pending.

Stage 1 trains one LoRA per concept with the EraseAnything trainer and a frozen teacher (``target_erasure/`` is the
authors' modified copy of EraseAnything). Stage 2 needs no training: in the first sampling steps the velocity of the
base model is replaced, image token by image token, by that of the concept LoRA that changes it most.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from peft import inject_adapter_in_model, set_peft_model_state_dict
from peft.tuners.tuners_utils import BaseTunerLayer
from pydantic import Field

from ceu.methods.eraseanything import TrainHParams, lora_config, read_lora, train_concept_lora
from ceu.ops.lora import extract_peft_lora_artifacts
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(TrainHParams):
    """``erase`` holds one training prompt per concept, ``anchor`` the prompts without the concept, ``preserve`` the
    irrelevant concepts. The mask settings are those of the README command; steps are counted for 28-step sampling."""

    frozen_teacher: bool = True
    keywords: list[str] = Field(default_factory=list)  # one per erase prompt; default: the whole prompts
    synonyms: dict[str, list[str]] = Field(default_factory=dict)  # by keyword; empty: the keyword itself
    image_root: str | None = None  # folder with one image folder per keyword; default: generated with the base model
    lora_paths: list[str] = Field(default_factory=list)  # trained LoRAs, one per erase prompt: skips stage 1
    blend_steps: int = Field(default=22, ge=1)  # steps 0..21, both included
    mask_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    q_low: float = Field(default=0.1, ge=0.0, le=1.0)
    q_high: float = Field(default=0.9, ge=0.0, le=1.0)


def blend(v_base: torch.Tensor, v_loras: torch.Tensor, threshold: float, q_low: float, q_high: float) -> torch.Tensor:
    """Mix base [B, L, C] and concept velocities [K, B, L, C] with one binary mask per concept over the L tokens."""
    d = (v_base - v_loras).float().norm(dim=-1)
    low, high = d.quantile(q_low, dim=-1, keepdim=True), d.quantile(q_high, dim=-1, keepdim=True)
    strength = ((d - low) / (high - low + 1e-6)).clamp(0.0, 1.0)
    share = d / (d.sum(dim=0) + 1e-6)
    mask = (share * strength >= threshold).to(v_base.dtype)[..., None]
    return (mask.sum(dim=0) == 0).to(v_base.dtype) * v_base + (mask * v_loras).sum(dim=0)


class _BlendHook:
    """Forward hook on the transformer. LoRAs are off outside the hook, so ``output`` is the base velocity."""

    def __init__(self, transformer: torch.nn.Module, cfg: dict[str, Any]) -> None:
        self.layers = [m for m in transformer.modules() if isinstance(m, BaseTunerLayer)]
        self.cfg = cfg
        self.step = 0
        self.use(None)

    def use(self, adapter: str | None) -> None:
        for layer in self.layers:
            layer.enable_adapters(adapter is not None)
            if adapter is not None:
                layer.set_adapter(adapter, inference_mode=True)

    def __call__(self, module: torch.nn.Module, args: tuple, kwargs: dict[str, Any], output: Any) -> Any:
        # ponytail: counts calls from t = 1, so it needs one transformer call per step (as FluxPipeline without true CFG)
        if float(kwargs["timestep"].max()) >= 1.0:
            self.step = 0
        self.step += 1
        if self.step > self.cfg["blend_steps"]:
            return output
        try:
            v_loras = []
            for i in range(self.cfg["n_concepts"]):
                self.use(f"concept{i}")
                v_loras.append(module.forward(*args, **kwargs)[0])
        finally:
            self.use(None)
        v = blend(output[0], torch.stack(v_loras), self.cfg["mask_threshold"], self.cfg["q_low"], self.cfg["q_high"])
        return (v, *output[1:])


def attach(backbone: Any, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Install the concept LoRAs and the blending hook; also used to reload a saved run."""
    transformer = backbone.transformer
    for i in range(cfg["n_concepts"]):
        name = f"concept{i}"
        state = {k.removeprefix(f"{name}/"): v for k, v in tensors.items() if k.startswith(f"{name}/")}
        inject_adapter_in_model(lora_config(state), transformer, adapter_name=name)
        res = set_peft_model_state_dict(transformer, state, adapter_name=name)
        if res.unexpected_keys:
            raise RuntimeError(f"LoRA keys do not fit the transformer: {res.unexpected_keys[:3]}")
    transformer.eval().requires_grad_(False)
    transformer.register_forward_hook(_BlendHook(transformer, cfg), with_kwargs=True)


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train or load one LoRA per concept and return the inference-time blending artifact."""
    n = len(spec.erase)
    if n < 2:
        raise ValueError("Mosaic blends several concepts: give at least two erase prompts. For one, use eraseanything.")
    keywords = hp.keywords or spec.erase
    anchors = [spec.anchor] * n if isinstance(spec.anchor, str) else spec.anchor
    if not len(keywords) == len(anchors) == len(hp.lora_paths or spec.erase) == n:
        raise ValueError(f"anchor, keywords and lora_paths need one entry for each of the {n} erase prompts.")

    t0 = time.perf_counter()
    tensors: dict[str, torch.Tensor] = {}
    metrics: dict[str, Any] = {}
    for i, (prompt, anchor, keyword) in enumerate(zip(spec.erase, anchors, keywords, strict=True)):
        if hp.lora_paths:
            state = read_lora(hp.lora_paths[i])
        else:
            peft_tr, losses = train_concept_lora(
                backbone,
                hp,
                prompt=prompt,
                anchor=anchor,
                keyword=keyword,
                synonyms=hp.synonyms.get(keyword, []),
                irrelevant=spec.preserve,
                image_dir=Path(hp.image_root) / keyword if hp.image_root else None,
                seed=spec.seed,
            )
            state = {k.removeprefix("base_model.model."): v for k, v in extract_peft_lora_artifacts(peft_tr)[0].items()}
            backbone.transformer = peft_tr.unload()
            metrics |= {f"concept{i}_{k}": v for k, v in losses.items()}
            logger.info("Mosaic LoRA %d/%d (%s) trained: %s", i + 1, n, keyword, losses)
        tensors |= {f"concept{i}/{k}": v for k, v in state.items()}

    cfg = {
        "n_concepts": n,
        "concepts": list(keywords),
        **{k: getattr(hp, k) for k in ("blend_steps", "mask_threshold", "q_low", "q_high")},
    }
    attach(backbone, cfg, tensors)
    metrics["wall_s"] = round(time.perf_counter() - t0, 2)
    return {"edited": [], "hook_config": cfg, "hook_tensors": tensors, "metrics": metrics}
