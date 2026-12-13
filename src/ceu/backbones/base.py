# MIT License — Copyright (c) 2026 CEUniverse authors
"""Shared Backbone protocol, TextCond dataclass, and model_index dispatcher."""
from __future__ import annotations

import json
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from PIL import Image

from ceu.spec import BackboneRef

BackboneFamily = Literal["sd_unet", "sdxl_unet", "flux_mmdit"]
TargetSpace = Literal["eps", "v", "flow"]
ParamRole = Literal["text_kv", "text_attn", "non_text", "all", "text_encoder"]

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class TextCond:
    tokens: torch.Tensor
    pooled: torch.Tensor | None
    mask: torch.Tensor
    eot_index: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)


class Backbone(Protocol):
    family: BackboneFamily
    target_space: TargetSpace

    def load(self, source: str | Path, dtype: torch.dtype, device: str | torch.device) -> None: ...

    def encode(self, prompts: list[str], grad: bool = False) -> TextCond: ...

    def token_embeddings(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def encode_from_embeddings(
        self, embeds: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> TextCond: ...

    def text_encoders(self) -> list[torch.nn.Module]: ...

    def edit_targets(self, role: ParamRole) -> dict[str, torch.nn.Module]: ...

    def parameters(self, role: ParamRole) -> dict[str, torch.nn.Parameter]: ...

    def cross_attn_layers(self) -> list[torch.nn.Module]: ...

    def predict(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: TextCond, guidance: float | torch.Tensor | None = None
    ) -> torch.Tensor: ...

    def predict_cfg(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: TextCond, uncond: TextCond, scale: float
    ) -> torch.Tensor: ...

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor: ...

    def timesteps(self, n_steps: int) -> torch.Tensor: ...

    def denoise_to(
        self,
        t_index: int,
        cond: TextCond,
        seed: int,
        n_steps: int = 50,
        guidance_scale: float = 7.5,
        uncond: TextCond | None = None,
    ) -> torch.Tensor: ...

    def capture_attention(self, layers: list[str] | None = None) -> AbstractContextManager[dict[str, torch.Tensor]]: ...

    def sample(
        self,
        prompts: list[str],
        seeds: list[int],
        steps: int = 50,
        guidance_scale: float = 7.5,
        size: int = 512,
        negative_prompt: list[str] | None = None,
        batch_size: int = 1,
    ) -> list[Image.Image]: ...

    def save_delta(self, path: str | Path, edited_names: list[str] | None = None) -> None: ...

    def load_delta(self, path: str | Path, strict_base: bool = True) -> None: ...


def load_backbone(ref: BackboneRef, device: str | torch.device = "cpu") -> Backbone:
    """Inspect model_index.json and instantiate the matching Backbone."""
    model_dir = Path(ref.path)
    idx_path = model_dir / "model_index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"missing model_index.json in {model_dir}")
    idx = json.loads(idx_path.read_text())
    cls_name = idx.get("_class_name")
    dtype = DTYPE_MAP[ref.dtype]

    if cls_name == "StableDiffusionPipeline":
        from ceu.backbones.sd_unet import SDUNetBackbone

        bb = SDUNetBackbone()
        bb.load(model_dir, dtype=dtype, device=device)
        return bb
    if cls_name == "FluxPipeline":
        from ceu.backbones.flux_mmdit import FluxBackbone

        bb_flux = FluxBackbone()
        bb_flux.load(model_dir, dtype=dtype, device=device)
        return bb_flux
    raise ValueError(f"unsupported pipeline class in model_index.json: {cls_name!r}")
