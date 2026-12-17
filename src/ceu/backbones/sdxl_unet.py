# MIT License — Copyright (c) 2026 CEUniverse authors
"""Stable Diffusion XL base backbone: the SD UNet backbone plus a second text encoder and the size inputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import diffusers
import torch
import torch.nn as nn
from diffusers import StableDiffusionXLPipeline
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

from ceu.backbones.base import BackboneFamily, ParamRole, TextCond
from ceu.backbones.sd_unet import SDUNetBackbone

NO_EMBEDDINGS = "SDXL has two token embeddings: methods that learn one and white-box attacks are not ported to it"


class SDXLUNetBackbone(SDUNetBackbone):
    """``TextCond.tokens`` joins both encoders' second-to-last states; ``pooled`` is the second encoder's projection."""

    family: BackboneFamily = "sdxl_unet"
    tokenizer_2: CLIPTokenizer
    text_encoder_2: CLIPTextModelWithProjection

    def load(self, source: str | Path, dtype: torch.dtype, device: str | torch.device) -> None:
        super().load(source, dtype, device)
        src = str(source)
        self.tokenizer_2 = CLIPTokenizer.from_pretrained(src, subfolder="tokenizer_2", local_files_only=True)
        self.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            src, subfolder="text_encoder_2", dtype=dtype, local_files_only=True
        ).to(self.device)
        self._zero_empty_prompt = json.loads((Path(source) / "model_index.json").read_text()).get(
            "force_zeros_for_empty_prompt", True
        )

    def _load_scheduler(self, src: Path) -> Any:
        name = json.loads((src / "scheduler" / "scheduler_config.json").read_text())["_class_name"]
        return getattr(diffusers, name).from_pretrained(str(src), subfolder="scheduler", local_files_only=True)

    @property
    def default_size(self) -> int:
        return int(self.unet.config.sample_size) * 2 ** (len(self.vae.config.block_out_channels) - 1 if self.vae else 3)

    def time_ids(self, batch: int, size: int | None = None) -> torch.Tensor:
        """Original size, crop and target size of a square image without cropping."""
        s = size or self.default_size
        return torch.tensor([[s, s, 0, 0, s, s]], device=self.device, dtype=self.dtype).repeat(batch, 1)

    def encode(self, prompts: list[str], grad: bool = False) -> TextCond:
        states = []
        with torch.set_grad_enabled(grad):
            for tokenizer, encoder in ((self.tokenizer, self.text_encoder), (self.tokenizer_2, self.text_encoder_2)):
                tok = tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                out = encoder(input_ids=tok.input_ids, output_hidden_states=True)
                states.append(out.hidden_states[-2])
        mask = tok.attention_mask
        return TextCond(
            tokens=torch.cat(states, dim=-1),
            pooled=out.text_embeds,
            mask=mask,
            eot_index=mask.sum(dim=1) - 1,
            extras={"time_ids": self.time_ids(len(prompts))},
        )

    def token_embeddings(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError(NO_EMBEDDINGS)

    def encode_from_embeddings(
        self, embeds: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> TextCond:
        raise NotImplementedError(NO_EMBEDDINGS)

    def text_encoders(self) -> list[nn.Module]:
        return [self.text_encoder, self.text_encoder_2]

    def edit_targets(self, role: ParamRole) -> dict[str, nn.Module]:
        if role == "text_encoder":
            return {"text_encoder": self.text_encoder, "text_encoder_2": self.text_encoder_2}
        return super().edit_targets(role)

    def parameters(self, role: ParamRole) -> dict[str, nn.Parameter]:
        params = super().parameters(role)
        if role == "text_encoder":
            params |= {f"text_encoder_2.{name}": p for name, p in self.text_encoder_2.named_parameters()}
        return params

    def _pipeline(self) -> StableDiffusionXLPipeline:
        return StableDiffusionXLPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            text_encoder_2=self.text_encoder_2,
            tokenizer=self.tokenizer,
            tokenizer_2=self.tokenizer_2,
            unet=self.unet,
            scheduler=self.scheduler,
            force_zeros_for_empty_prompt=self._zero_empty_prompt,
            add_watermarker=False,
        )
