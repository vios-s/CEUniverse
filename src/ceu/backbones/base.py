# MIT License — Copyright (c) 2026 CEUniverse authors
"""Shared Backbone protocol, TextCond dataclass, and model_index dispatcher."""
from __future__ import annotations

import json
import warnings
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

import torch
from PIL import Image
from safetensors.torch import load_file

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
    """Encoded prompts, as the denoiser consumes them.

    ``tokens`` are the per-token embeddings (batch, tokens, dim), ``pooled`` the pooled embedding (SDXL and FLUX,
    else None), ``mask`` the attention mask and ``eot_index`` the position of each prompt's end-of-text token.
    ``extras`` holds what else a family needs, such as SDXL's ``time_ids``.
    """

    tokens: torch.Tensor
    pooled: torch.Tensor | None
    mask: torch.Tensor
    eot_index: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

    def map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> TextCond:
        """Apply ``fn`` to every tensor with a batch dimension, e.g. to slice, repeat or cast (UNet backbones only)."""
        extras = {**self.extras, "time_ids": fn(self.extras["time_ids"])} if "time_ids" in self.extras else self.extras
        return TextCond(
            tokens=fn(self.tokens),
            pooled=None if self.pooled is None else fn(self.pooled),
            mask=fn(self.mask),
            eot_index=fn(self.eot_index),
            extras=extras,
        )


def unet_inputs(*conds: torch.Tensor | TextCond) -> dict[str, Any]:
    """Keyword arguments of a UNet call for these conditions, stacked along the batch.

    Plain token tensors are enough for SD 1.x and 2.x. SDXL also needs the pooled embedding and the image size, so it
    takes ``TextCond``.
    """
    kwargs: dict[str, Any] = {
        "encoder_hidden_states": torch.cat([c.tokens if isinstance(c, TextCond) else c for c in conds])
    }
    if all(isinstance(c, TextCond) and "time_ids" in c.extras for c in conds):
        kwargs["added_cond_kwargs"] = {
            "text_embeds": torch.cat([c.pooled for c in conds]),
            "time_ids": torch.cat([c.extras["time_ids"] for c in conds]),
        }
    return kwargs


class Backbone(Protocol):
    """What every model family (SD1.x/2.x, SDXL, FLUX) provides to methods. Get one with ``load_backbone``.

    ``family`` names the architecture and ``target_space`` what the denoiser predicts.
    """

    family: BackboneFamily
    target_space: TargetSpace

    def load(self, source: str | Path, dtype: torch.dtype, device: str | torch.device) -> None:
        """Load the diffusers pipeline at ``source`` in ``dtype`` on ``device``."""

    def encode(self, prompts: list[str], grad: bool = False) -> TextCond:
        """Encode prompts with the text encoder(s); ``grad=True`` keeps the graph for training the encoder."""

    def token_embeddings(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Input token embeddings, token ids and attention mask, before the text encoder. Used by attacks that optimise embeddings."""

    def encode_from_embeddings(
        self, embeds: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> TextCond:
        """Finish encoding from (possibly edited) input embeddings, as returned by ``token_embeddings``."""

    def text_encoders(self) -> list[torch.nn.Module]:
        """The text encoder modules, for methods that edit or fine-tune them."""

    def edit_targets(self, role: ParamRole) -> dict[str, torch.nn.Module]:
        """Modules for a role: ``text_kv`` (cross-attention key and value projections), ``text_attn`` (all cross-attention
        layers), ``non_text`` (the other Linear and Conv layers), ``all`` (the whole denoiser) or ``text_encoder``."""

    def parameters(self, role: ParamRole) -> dict[str, torch.nn.Parameter]:
        """Parameters for a role (see ``edit_targets``), keyed by the full names that ``save_delta`` records."""

    def cross_attn_layers(self) -> list[torch.nn.Module]:
        """Cross-attention modules in a fixed order, the same as the authors' code of closed-form methods uses."""

    def predict(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: TextCond, guidance: float | torch.Tensor | None = None
    ) -> torch.Tensor:
        """The denoiser output for latents ``x_t`` at ``t`` (noise, v or flow, see ``target_space``). ``guidance`` is
        FLUX's distilled guidance; other families ignore it."""

    def predict_cfg(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: TextCond, uncond: TextCond, scale: float
    ) -> torch.Tensor:
        """Classifier-free guided prediction: ``uncond + scale * (cond - uncond)``."""

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Noise clean latents ``x0`` to timestep ``t`` with the training noise schedule."""

    def timesteps(self, n_steps: int) -> torch.Tensor:
        """The sampler's timesteps for ``n_steps`` steps, from noisiest to cleanest."""

    def denoise_to(
        self,
        t_index: int,
        cond: TextCond,
        seed: int,
        n_steps: int = 50,
        guidance_scale: float = 7.5,
        uncond: TextCond | None = None,
    ) -> torch.Tensor:
        """Sample from seeded noise for the first ``t_index`` of ``n_steps`` DDIM steps and return those latents.
        Training methods use it to reach an intermediate timestep."""

    def capture_attention(self, layers: list[str] | None = None) -> AbstractContextManager[dict[str, torch.Tensor]]:
        """Context manager that records cross-attention maps of ``layers`` (all if None) into the dict it yields."""

    def sample(
        self,
        prompts: list[str],
        seeds: list[int],
        steps: int = 50,
        guidance_scale: float = 7.5,
        size: int = 512,
        negative_prompt: list[str] | None = None,
        batch_size: int = 1,
    ) -> list[Image.Image]:
        """Generate one image per prompt, each from its own seed, with classifier-free guidance."""

    def save_delta(self, path: str | Path, edited_names: list[str] | None = None) -> None:
        """Save the named parameters (all if None) with the base model's hashes, so ``load_delta`` can check the base."""

    def load_delta(self, path: str | Path, strict_base: bool = True) -> None:
        """Load a saved delta into this model; ``strict_base`` refuses a delta made from another base model."""


def check_base_hashes(expected: dict[str, str], actual: dict[str, str]) -> None:
    """Raise if a delta was made from other base weights.

    Keys are ``unet`` for one weight file and ``unet/<file>`` for several, so files are compared per component.
    A base may hold extra copies of the same component (fp16 next to fp32), hence subset rather than equality.
    """
    def by_component(hashes: dict[str, str]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for key, sha in hashes.items():
            out.setdefault(key.split("/")[0], set()).add(sha)
        return out

    have = by_component(actual)
    for comp, want in by_component(expected).items():
        got = have.get(comp)
        if not got:
            warnings.warn(f"cannot check the base weights: no safetensors hash for component {comp!r}", stacklevel=2)
        elif not (want <= got or got <= want):
            raise ValueError(f"base component {comp!r} hash mismatch: expected {sorted(want)}, got {sorted(got)}")


def load_delta_into(
    params: dict[str, torch.nn.Parameter], path: str | Path, base_hashes: dict[str, str], strict_base: bool = True
) -> None:
    """Copy the replacement tensors of a saved delta into ``params``."""
    in_dir = Path(path)
    if strict_base:
        meta = json.loads((in_dir / "delta.json").read_text())
        check_base_hashes(meta.get("base_component_sha256") or {}, base_hashes)
    tensors = load_file(str(in_dir / "edited.safetensors"))
    for k, val in tensors.items():
        if k not in params:
            raise KeyError(f"unknown parameter key in delta: {k!r}")
        if val.shape != params[k].shape:
            raise ValueError(f"delta tensor {k!r} has shape {tuple(val.shape)}, the model has {tuple(params[k].shape)}")
    with torch.no_grad():
        for k, val in tensors.items():
            params[k].data.copy_(val.to(device=params[k].device, dtype=params[k].dtype))


PIPELINE_FAMILIES: dict[str, BackboneFamily] = {
    "StableDiffusionPipeline": "sd_unet",
    "StableDiffusionXLPipeline": "sdxl_unet",
    "FluxPipeline": "flux_mmdit",
}


def backbone_family(path: str | Path) -> BackboneFamily:
    """Read a Diffusers directory's model_index.json and return its family (no weights loaded)."""
    idx_path = Path(path) / "model_index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"missing model_index.json in {path}")
    cls_name = json.loads(idx_path.read_text()).get("_class_name")
    if cls_name not in PIPELINE_FAMILIES:
        raise ValueError(f"unsupported pipeline class in model_index.json: {cls_name!r}")
    return PIPELINE_FAMILIES[cls_name]


def load_backbone(ref: BackboneRef, device: str | torch.device = "cpu") -> Backbone:
    """Inspect model_index.json and instantiate the matching Backbone."""
    model_dir = Path(ref.path)
    family = backbone_family(model_dir)
    dtype = DTYPE_MAP[ref.dtype]

    if family in ("sd_unet", "sdxl_unet"):
        from ceu.backbones.sd_unet import SDUNetBackbone
        from ceu.backbones.sdxl_unet import SDXLUNetBackbone

        bb = SDUNetBackbone() if family == "sd_unet" else SDXLUNetBackbone()
        bb.load(model_dir, dtype=dtype, device=device)
        return bb
    from ceu.backbones.flux_mmdit import FluxBackbone

    bb_flux = FluxBackbone()
    bb_flux.load(model_dir, dtype=dtype, device=device)
    return bb_flux
