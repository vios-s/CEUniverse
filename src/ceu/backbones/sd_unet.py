# MIT License — Copyright (c) 2026 CEUniverse authors
"""Stable Diffusion 1.x UNet backbone implementation."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DDPMScheduler,
    PNDMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import CLIPTextModel, CLIPTokenizer
from transformers.masking_utils import create_causal_mask

from ceu.backbones.base import BackboneFamily, ParamRole, TargetSpace, TextCond
from ceu.manifest import component_hashes


class _AttentionCaptureProcessor:
    """Explicit-softmax attention processor that records head-averaged probabilities [B, Q, K]."""

    def __init__(self, storage: dict[str, torch.Tensor], layer_name: str) -> None:
        self.storage = storage
        self.layer_name = layer_name

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        else:
            batch_size = hidden_states.shape[0]

        sequence_length = (
            hidden_states.shape[1] if encoder_hidden_states is None else encoder_hidden_states.shape[1]
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        q_len, k_len = attention_probs.shape[1], attention_probs.shape[2]
        self.storage[self.layer_name] = (
            attention_probs.detach().view(batch_size, attn.heads, q_len, k_len).mean(dim=1)
        )

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states / attn.rescale_output_factor


class SDUNetBackbone:
    """Backbone adapter for Stable Diffusion 1.x UNet pipelines."""

    family: BackboneFamily = "sd_unet"
    target_space: TargetSpace
    denoiser_prefix: str = "unet."

    @property
    def denoiser(self) -> UNet2DConditionModel:
        return self.unet

    def __init__(self) -> None:
        self.source: Path | None = None
        self.dtype: torch.dtype = torch.float32
        self.device: torch.device = torch.device("cpu")
        self.tokenizer: CLIPTokenizer
        self.text_encoder: CLIPTextModel
        self.unet: UNet2DConditionModel
        self.scheduler: PNDMScheduler
        self.vae: AutoencoderKL | None = None
        self._ddpm_scheduler: DDPMScheduler
        self._ddim_scheduler: DDIMScheduler
        self._base_hashes: dict[str, str] = {}

    def load(self, source: str | Path, dtype: torch.dtype, device: str | torch.device) -> None:
        src = Path(source)
        self.source = src
        self.dtype = dtype
        self.device = torch.device(device)

        self.tokenizer = CLIPTokenizer.from_pretrained(str(src), subfolder="tokenizer", local_files_only=True)
        self.text_encoder = CLIPTextModel.from_pretrained(
            str(src), subfolder="text_encoder", dtype=dtype, local_files_only=True
        ).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(
            str(src), subfolder="unet", dtype=dtype, local_files_only=True
        ).to(self.device)
        self.scheduler = PNDMScheduler.from_pretrained(str(src), subfolder="scheduler", local_files_only=True)
        self._ddpm_scheduler = DDPMScheduler.from_config(self.scheduler.config)
        self._ddim_scheduler = DDIMScheduler.from_config(self.scheduler.config)

        pred_type = getattr(self.scheduler.config, "prediction_type", "epsilon")
        if pred_type == "epsilon":
            self.target_space = "eps"
        elif pred_type == "v_prediction":
            self.target_space = "v"
        else:
            raise ValueError(f"unsupported prediction_type: {pred_type!r}")

        if (src / "vae").is_dir():
            self.vae = AutoencoderKL.from_pretrained(
                str(src), subfolder="vae", dtype=dtype, local_files_only=True
            ).to(self.device)
        else:
            self.vae = None

        self._base_hashes = component_hashes(src)

    def encode(self, prompts: list[str], grad: bool = False) -> TextCond:
        tok = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tok.input_ids.to(self.device)
        mask = tok.attention_mask.to(self.device)
        eot_index = mask.sum(dim=1) - 1
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            tokens = self.text_encoder(input_ids=input_ids)[0]
        return TextCond(tokens=tokens, pooled=None, mask=mask, eot_index=eot_index)

    def token_embeddings(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tok = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tok.input_ids.to(self.device)
        mask = tok.attention_mask.to(self.device)
        tm = getattr(self.text_encoder, "text_model", self.text_encoder)
        embeds = tm.embeddings.token_embedding(input_ids)
        return embeds, input_ids, mask

    def encode_from_embeddings(
        self, embeds: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> TextCond:
        tm = getattr(self.text_encoder, "text_model", self.text_encoder)
        hidden_states = tm.embeddings(inputs_embeds=embeds)
        causal_mask = create_causal_mask(
            config=tm.config,
            inputs_embeds=hidden_states,
            attention_mask=None,
            cache=None,
        )
        enc_outputs = tm.encoder(
            inputs_embeds=hidden_states,
            attention_mask=causal_mask,
            is_causal=True,
        )
        tokens = tm.final_layer_norm(enc_outputs.last_hidden_state)
        mask = attention_mask.to(self.device) if attention_mask is not None else torch.ones_like(input_ids)
        eot_index = mask.sum(dim=1) - 1
        return TextCond(tokens=tokens, pooled=None, mask=mask, eot_index=eot_index)

    def text_encoders(self) -> list[nn.Module]:
        return [self.text_encoder]

    def edit_targets(self, role: ParamRole) -> dict[str, nn.Module]:
        if role == "text_kv":
            return {
                name: mod
                for name, mod in self.unet.named_modules()
                if name.endswith("attn2.to_k") or name.endswith("attn2.to_v")
            }
        if role == "text_attn":
            return {
                name: mod
                for name, mod in self.unet.named_modules()
                if (".attn2." in name or name.startswith("attn2.")) and isinstance(mod, nn.Linear)
            }
        if role == "text_encoder":
            return {"text_encoder": self.text_encoder}
        if role == "all":
            return {"unet": self.unet}
        if role == "non_text":
            return {
                name: mod
                for name, mod in self.unet.named_modules()
                if isinstance(mod, (nn.Linear, nn.Conv2d))
                and not (".attn2." in name or name.startswith("attn2."))
            }
        raise ValueError(f"unknown role: {role!r}")

    def parameters(self, role: ParamRole) -> dict[str, nn.Parameter]:
        if role == "text_kv":
            return {
                f"unet.{name}": p
                for name, p in self.unet.named_parameters()
                if "attn2.to_k." in name or "attn2.to_v." in name
            }
        if role == "text_attn":
            return {
                f"unet.{name}": p
                for name, p in self.unet.named_parameters()
                if ".attn2." in name or name.startswith("attn2.")
            }
        if role == "non_text":
            return {
                f"unet.{name}": p
                for name, p in self.unet.named_parameters()
                if not (".attn2." in name or name.startswith("attn2."))
            }
        if role == "all":
            return {f"unet.{name}": p for name, p in self.unet.named_parameters()}
        if role == "text_encoder":
            return {f"text_encoder.{name}": p for name, p in self.text_encoder.named_parameters()}
        raise ValueError(f"unknown role: {role!r}")

    def cross_attn_layers(self) -> list[nn.Module]:
        """Return attn2 modules in erase-eval's canonical traversal order."""
        layers: list[nn.Module] = []
        for name, net in self.unet.named_children():
            if "up" in name or "down" in name:
                for block in net:
                    if "Cross" in block.__class__.__name__:
                        for attn in block.attentions:
                            layers.extend(t.attn2 for t in attn.transformer_blocks)
            if "mid" in name:
                for attn in net.attentions:
                    layers.extend(t.attn2 for t in attn.transformer_blocks)
        return layers

    def predict(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: TextCond, guidance: float | torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.unet(x_t, t, encoder_hidden_states=cond.tokens).sample

    def predict_cfg(
        self, x_t: torch.Tensor, t: torch.Tensor, cond: TextCond, uncond: TextCond, scale: float
    ) -> torch.Tensor:
        x_in = torch.cat([x_t, x_t], dim=0)
        t_in = t.repeat(2) if t.ndim >= 1 else t
        c_in = torch.cat([uncond.tokens, cond.tokens], dim=0)
        noise_uncond, noise_cond = self.unet(x_in, t_in, encoder_hidden_states=c_in).sample.chunk(2)
        return noise_uncond + scale * (noise_cond - noise_uncond)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self._ddpm_scheduler.add_noise(x0, noise, t)

    def timesteps(self, n_steps: int) -> torch.Tensor:
        self._ddim_scheduler.set_timesteps(n_steps, device=self.device)
        return self._ddim_scheduler.timesteps

    @torch.no_grad()
    def denoise_to(
        self,
        t_index: int,
        cond: TextCond,
        seed: int,
        n_steps: int = 50,
        guidance_scale: float = 7.5,
        uncond: TextCond | None = None,
    ) -> torch.Tensor:
        sched = DDIMScheduler.from_config(self.scheduler.config)
        sched.set_timesteps(n_steps, device=self.device)
        bs = cond.tokens.shape[0]
        if uncond is None:
            uncond = self.encode([""] * bs, grad=False)

        shape = (bs, self.unet.config.in_channels, self.unet.config.sample_size, self.unet.config.sample_size)
        gen = torch.Generator("cpu").manual_seed(seed)
        latents = torch.randn(shape, generator=gen, dtype=self.dtype).to(self.device)
        latents = latents * sched.init_noise_sigma

        for t in sched.timesteps[:t_index]:
            latent_in = sched.scale_model_input(latents, t)
            noise_pred = self.predict_cfg(latent_in, t, cond, uncond, guidance_scale)
            latents = sched.step(noise_pred, t, latents, eta=0.0).prev_sample
        return latents

    @contextmanager
    def capture_attention(self, layers: list[str] | None = None) -> Iterator[dict[str, torch.Tensor]]:
        orig_procs = dict(self.unet.attn_processors)
        captured: dict[str, torch.Tensor] = {}
        target_set = set(layers) if layers is not None else None
        new_procs = dict(orig_procs)
        for proc_key in orig_procs:
            if "attn2" not in proc_key:
                continue
            layer_name = proc_key.removesuffix(".processor")
            if target_set is not None and layer_name not in target_set:
                continue
            new_procs[proc_key] = _AttentionCaptureProcessor(captured, layer_name)
        self.unet.set_attn_processor(new_procs)
        try:
            yield captured
        finally:
            self.unet.set_attn_processor(orig_procs)

    @torch.no_grad()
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
        if self.vae is None:
            raise RuntimeError("sample() requires a VAE component")
        if len(prompts) != len(seeds):
            raise ValueError("prompts and seeds must have equal length")
        if negative_prompt is not None and len(negative_prompt) != len(prompts):
            raise ValueError("negative_prompt must match prompts length")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        pipe = StableDiffusionPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            unet=self.unet,
            scheduler=self.scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        pipe.set_progress_bar_config(disable=True)

        images: list[Image.Image] = []
        for start in range(0, len(prompts), batch_size):
            end = start + batch_size
            chunk_prompts = prompts[start:end]
            chunk_seeds = seeds[start:end]
            gens = [torch.Generator("cpu").manual_seed(s) for s in chunk_seeds]
            gen_arg: torch.Generator | list[torch.Generator] = gens[0] if len(gens) == 1 else gens
            neg_arg = negative_prompt[start:end] if negative_prompt is not None else None
            out = pipe(
                chunk_prompts,
                negative_prompt=neg_arg,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                height=size,
                width=size,
                generator=gen_arg,
            )
            images.extend(out.images)
        return images

    def _all_param_map(self) -> dict[str, nn.Parameter]:
        return {**self.parameters("all"), **self.parameters("text_encoder")}

    def save_delta(self, path: str | Path, edited_names: list[str] | None = None) -> None:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        all_params = self._all_param_map()
        keys = list(edited_names) if edited_names is not None else list(all_params.keys())
        tensors: dict[str, torch.Tensor] = {}
        dtypes: dict[str, str] = {}
        for k in keys:
            if k not in all_params:
                raise KeyError(f"unknown edited parameter key: {k!r}")
            t = all_params[k].detach().to("cpu").contiguous().clone()
            tensors[k] = t
            dtypes[k] = str(t.dtype)

        save_file(tensors, str(out_dir / "edited.safetensors"))
        meta = {
            "base_source": str(self.source) if self.source is not None else None,
            "base_component_sha256": self._base_hashes,
            "keys": keys,
            "dtypes": dtypes,
        }
        (out_dir / "delta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    def load_delta(self, path: str | Path, strict_base: bool = True) -> None:
        in_dir = Path(path)
        meta = json.loads((in_dir / "delta.json").read_text())
        if strict_base:
            expected_hashes = meta.get("base_component_sha256") or {}
            for comp, expected_sha in expected_hashes.items():
                actual_sha = self._base_hashes.get(comp)
                if actual_sha is not None and actual_sha != expected_sha:
                    raise ValueError(
                        f"base component {comp!r} hash mismatch: expected {expected_sha}, got {actual_sha}"
                    )

        tensors = load_file(str(in_dir / "edited.safetensors"))
        all_params = self._all_param_map()
        with torch.no_grad():
            for k, val in tensors.items():
                if k not in all_params:
                    raise KeyError(f"unknown parameter key in delta: {k!r}")
                param = all_params[k]
                param.data.copy_(val.to(device=param.device, dtype=param.dtype))
