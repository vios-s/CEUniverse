# MIT License — Copyright (c) 2026 CEUniverse authors
"""FLUX.1 MMDiT rectified-flow backbone implementation."""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from diffusers.models.transformers.transformer_flux import (
    _get_qkv_projections,
    apply_rotary_emb,
)
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import CLIPTextModel, CLIPTokenizer, PreTrainedTokenizerFast, T5EncoderModel

from ceu.backbones.base import BackboneFamily, ParamRole, TargetSpace, TextCond
from ceu.manifest import component_hashes


def set_flux_scheduler_timesteps(
    scheduler: FlowMatchEulerDiscreteScheduler,
    num_steps: int,
    device: str | torch.device,
    *,
    image_seq_len: int = 1024,
) -> None:
    """Configure the FlowMatch timesteps that ``FluxPipeline`` uses: sigmas 1 .. 1/n, shifted by resolution."""
    cfg = scheduler.config
    sigmas = np.linspace(1.0, 1.0 / int(num_steps), int(num_steps))
    if getattr(cfg, "use_dynamic_shifting", False):
        base_seq_len = int(getattr(cfg, "base_image_seq_len", 256) or 256)
        max_seq_len = int(getattr(cfg, "max_image_seq_len", 4096) or 4096)
        base_shift = float(getattr(cfg, "base_shift", 0.5) or 0.5)
        max_shift = float(getattr(cfg, "max_shift", 1.15) or 1.15)
        slope = (max_shift - base_shift) / max(max_seq_len - base_seq_len, 1)
        intercept = base_shift - slope * base_seq_len
        mu = float(image_seq_len) * slope + intercept
        scheduler.set_timesteps(sigmas=sigmas, device=device, mu=mu)
    else:
        scheduler.set_timesteps(sigmas=sigmas, device=device)


class _FluxAttentionCaptureProcessor:
    """Explicit-softmax dual/single-stream processor recording head-averaged [B, L_img, L_txt] probs."""

    def __init__(self, storage: dict[str, torch.Tensor], layer_name: str) -> None:
        self.storage = storage
        self.layer_name = layer_name

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )
        query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
        value = value.unflatten(-1, (-1, attn.head_dim))

        txt_len = 0
        if attn.added_kv_proj_dim is not None and encoder_hidden_states is not None:
            txt_len = int(encoder_hidden_states.shape[1])
            encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (-1, attn.head_dim)))
            encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (-1, attn.head_dim)))
            encoder_value = encoder_value.unflatten(-1, (-1, attn.head_dim))

            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        # Transpose [B, L, H, D] -> [B, H, L, D] for explicit softmax capture
        q_t = query.permute(0, 2, 1, 3).to(torch.float32)
        k_t = key.permute(0, 2, 1, 3).to(torch.float32)
        v_t = value.permute(0, 2, 1, 3).to(torch.float32)

        scale = 1.0 / math.sqrt(float(attn.head_dim))
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * scale
        if attention_mask is not None:
            scores = scores + attention_mask.to(dtype=scores.dtype)
        probs = torch.softmax(scores, dim=-1)

        if encoder_hidden_states is not None and txt_len > 0:
            self.storage[self.layer_name] = probs[:, :, txt_len:, :txt_len].detach().mean(dim=1)

        out = torch.matmul(probs, v_t).permute(0, 2, 1, 3).flatten(2, 3).to(query.dtype)
        if encoder_hidden_states is not None:
            enc_out, img_out = out.split_with_sizes(
                [encoder_hidden_states.shape[1], out.shape[1] - encoder_hidden_states.shape[1]], dim=1
            )
            img_out = attn.to_out[0](img_out.contiguous())
            img_out = attn.to_out[1](img_out)
            enc_out = attn.to_add_out(enc_out.contiguous())
            return img_out, enc_out
        return out


class FluxBackbone:
    """Backbone adapter for FLUX.1 MMDiT pipelines (``diffusers.FluxPipeline``)."""

    family: BackboneFamily = "flux_mmdit"
    target_space: TargetSpace = "flow"
    denoiser_prefix: str = "transformer."

    def __init__(self) -> None:
        self.source: Path | None = None
        self.dtype: torch.dtype = torch.float32
        self.device: torch.device = torch.device("cpu")
        self.tokenizer: CLIPTokenizer
        self.text_encoder: CLIPTextModel
        self.tokenizer_2: PreTrainedTokenizerFast
        self.text_encoder_2: T5EncoderModel
        self.transformer: FluxTransformer2DModel
        self.scheduler: FlowMatchEulerDiscreteScheduler
        self.vae: AutoencoderKL | None = None
        self.max_sequence_length: int = 512
        self._base_hashes: dict[str, str] = {}

    @property
    def denoiser(self) -> FluxTransformer2DModel:
        return self.transformer

    def load(self, source: str | Path, dtype: torch.dtype, device: str | torch.device) -> None:
        src = Path(source)
        self.source = src
        self.dtype = dtype
        self.device = torch.device(device)

        self.tokenizer = CLIPTokenizer.from_pretrained(str(src), subfolder="tokenizer", local_files_only=True)
        self.text_encoder = CLIPTextModel.from_pretrained(
            str(src), subfolder="text_encoder", dtype=dtype, local_files_only=True
        ).to(self.device)
        self.tokenizer_2 = PreTrainedTokenizerFast.from_pretrained(
            str(src), subfolder="tokenizer_2", local_files_only=True
        )
        self.text_encoder_2 = T5EncoderModel.from_pretrained(
            str(src), subfolder="text_encoder_2", dtype=dtype, local_files_only=True
        ).to(self.device)
        self.transformer = FluxTransformer2DModel.from_pretrained(
            str(src), subfolder="transformer", dtype=dtype, local_files_only=True
        ).to(self.device)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(src), subfolder="scheduler", local_files_only=True
        )
        self.max_sequence_length = min(int(getattr(self.tokenizer_2, "model_max_length", 512)), 512)

        if (src / "vae").is_dir():
            self.vae = AutoencoderKL.from_pretrained(
                str(src), subfolder="vae", dtype=dtype, local_files_only=True
            ).to(self.device)
        else:
            self.vae = None

        self._base_hashes = component_hashes(src, ("transformer", "text_encoder", "text_encoder_2"))

    def _encode_clip_pooled(self, prompts: list[str], *, grad: bool = False) -> torch.Tensor:
        clip_tok = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        clip_ids = clip_tok.input_ids.to(self.device)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = self.text_encoder(input_ids=clip_ids, output_hidden_states=False)
        return out.pooler_output.to(dtype=self.dtype)

    def encode(self, prompts: list[str], grad: bool = False) -> TextCond:
        pooled = self._encode_clip_pooled(prompts, grad=grad)
        t5_tok = self.tokenizer_2(
            prompts,
            padding="max_length",
            max_length=self.max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        t5_ids = t5_tok.input_ids.to(self.device)
        mask = t5_tok.attention_mask.to(self.device)
        eot_index = (mask.sum(dim=1) - 1).clamp_min(0)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            tokens = self.text_encoder_2(input_ids=t5_ids, output_hidden_states=False)[0].to(dtype=self.dtype)
        txt_ids = torch.zeros((tokens.shape[1], 3), device=self.device, dtype=self.dtype)
        return TextCond(
            tokens=tokens,
            pooled=pooled,
            mask=mask,
            eot_index=eot_index,
            extras={"txt_ids": txt_ids},
        )

    def token_embeddings(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t5_tok = self.tokenizer_2(
            prompts,
            padding="max_length",
            max_length=self.max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = t5_tok.input_ids.to(self.device)
        mask = t5_tok.attention_mask.to(self.device)
        embeds = self.text_encoder_2.get_input_embeddings()(input_ids)
        return embeds, input_ids, mask

    def encode_from_embeddings(
        self,
        embeds: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pooled: torch.Tensor | None = None,
    ) -> TextCond:
        tokens = self.text_encoder_2(inputs_embeds=embeds, output_hidden_states=False)[0].to(dtype=self.dtype)
        mask = attention_mask.to(self.device) if attention_mask is not None else torch.ones_like(input_ids)
        eot_index = (mask.sum(dim=1) - 1).clamp_min(0)
        if pooled is None:
            pooled = self._encode_clip_pooled([""] * tokens.shape[0], grad=False)
        txt_ids = torch.zeros((tokens.shape[1], 3), device=self.device, dtype=self.dtype)
        return TextCond(
            tokens=tokens,
            pooled=pooled,
            mask=mask,
            eot_index=eot_index,
            extras={"txt_ids": txt_ids},
        )

    def text_encoders(self) -> list[nn.Module]:
        return [self.text_encoder, self.text_encoder_2]

    @staticmethod
    def _is_text_attn_name(name: str) -> bool:
        if name == "context_embedder" or name.startswith("context_embedder."):
            return True
        if name.startswith("time_text_embed.text_embedder."):
            return True
        return (".attn." in name) and (
            ".add_q_proj" in name
            or ".add_k_proj" in name
            or ".add_v_proj" in name
            or ".to_add_out" in name
        )

    def edit_targets(self, role: ParamRole) -> dict[str, nn.Module]:
        if role == "text_kv":
            out: dict[str, nn.Module] = {}
            for name, mod in self.transformer.named_modules():
                if isinstance(mod, nn.Linear) and (
                    name == "context_embedder" or name == "time_text_embed.text_embedder.linear_1"
                ):
                    out[name] = mod
            return out
        if role == "text_attn":
            return {
                name: mod
                for name, mod in self.transformer.named_modules()
                if isinstance(mod, nn.Linear) and self._is_text_attn_name(name)
            }
        if role == "non_text":
            return {
                name: mod
                for name, mod in self.transformer.named_modules()
                if isinstance(mod, (nn.Linear, nn.Conv2d)) and not self._is_text_attn_name(name)
            }
        if role == "all":
            return {"transformer": self.transformer}
        if role == "text_encoder":
            return {"text_encoder": self.text_encoder, "text_encoder_2": self.text_encoder_2}
        raise ValueError(f"unknown role: {role!r}")

    def parameters(self, role: ParamRole) -> dict[str, nn.Parameter]:
        if role == "text_kv":
            return {
                f"transformer.{name}": p
                for name, p in self.transformer.named_parameters()
                if name.startswith("context_embedder.")
                or name.startswith("time_text_embed.text_embedder.linear_1.")
            }
        if role == "text_attn":
            return {
                f"transformer.{name}": p
                for name, p in self.transformer.named_parameters()
                if self._is_text_attn_name(name)
            }
        if role == "non_text":
            return {
                f"transformer.{name}": p
                for name, p in self.transformer.named_parameters()
                if not self._is_text_attn_name(name)
            }
        if role == "all":
            return {f"transformer.{name}": p for name, p in self.transformer.named_parameters()}
        if role == "text_encoder":
            out = {f"text_encoder.{name}": p for name, p in self.text_encoder.named_parameters()}
            out.update({f"text_encoder_2.{name}": p for name, p in self.text_encoder_2.named_parameters()})
            return out
        raise ValueError(f"unknown role: {role!r}")

    def cross_attn_layers(self) -> list[nn.Module]:
        """Return dual-stream FluxAttention blocks in forward order."""
        return [blk.attn for blk in self.transformer.transformer_blocks]

    def default_packed_latent_shape(
        self, batch_size: int = 1, size: int | None = None
    ) -> tuple[tuple[int, int, int], torch.Tensor]:
        """Return ``((B, L_img, C_packed), img_ids)`` matching packed FLUX latent layout."""
        if self.vae is not None:
            vae_scale = 2 ** max(0, len(self.vae.config.block_out_channels) - 1)
            # 512 px is the training and evaluation size of the published FLUX erasure code
            px = int(size) if size is not None else min(512, int(getattr(self.vae.config, "sample_size", 16)))
        else:
            vae_scale = 8
            px = int(size) if size is not None else 64
        lat_h = max(2, 2 * (px // (vae_scale * 2)))
        lat_w = lat_h
        h_pack = lat_h // 2
        w_pack = lat_w // 2
        in_ch = int(self.transformer.config.in_channels)
        img_ids = FluxPipeline._prepare_latent_image_ids(
            batch_size, h_pack, w_pack, self.device, self.dtype
        )
        return (batch_size, h_pack * w_pack, in_ch), img_ids

    def _infer_img_ids(self, x_t: torch.Tensor, extras: dict[str, Any] | None = None) -> torch.Tensor:
        if extras and "img_ids" in extras and extras["img_ids"] is not None:
            return extras["img_ids"].to(device=x_t.device, dtype=x_t.dtype)
        l_img = int(x_t.shape[1])
        side = int(round(math.sqrt(l_img)))
        if side * side != l_img:
            img_ids = torch.zeros((l_img, 3), device=x_t.device, dtype=x_t.dtype)
            img_ids[:, 1] = torch.arange(l_img, device=x_t.device, dtype=x_t.dtype)
            return img_ids
        return FluxPipeline._prepare_latent_image_ids(x_t.shape[0], side, side, x_t.device, x_t.dtype)

    def _normalize_timestep(self, t: torch.Tensor, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t_t = t if torch.is_tensor(t) else torch.tensor(t, device=device, dtype=dtype)
        t_t = t_t.to(device=device, dtype=dtype)
        if t_t.ndim == 0:
            t_t = t_t.expand(batch_size)
        elif t_t.shape[0] != batch_size:
            t_t = t_t.reshape(-1).expand(batch_size)
        num_train = float(getattr(self.scheduler.config, "num_train_timesteps", 1000))
        return t_t / num_train

    def predict(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: TextCond,
        guidance: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs = x_t.shape[0]
        t_norm = self._normalize_timestep(t, bs, x_t.device, x_t.dtype)
        txt_ids = cond.extras.get("txt_ids") if cond.extras else None
        if txt_ids is None:
            txt_ids = torch.zeros((cond.tokens.shape[1], 3), device=x_t.device, dtype=x_t.dtype)
        else:
            txt_ids = txt_ids.to(device=x_t.device, dtype=x_t.dtype)
        img_ids = self._infer_img_ids(x_t, cond.extras)

        guid_arg: torch.Tensor | None = None
        if getattr(self.transformer.config, "guidance_embeds", False):
            g_val = 3.5 if guidance is None else guidance
            if torch.is_tensor(g_val):
                guid_arg = g_val.to(device=x_t.device, dtype=x_t.dtype).reshape(-1).expand(bs)
            else:
                guid_arg = torch.full((bs,), float(g_val), device=x_t.device, dtype=x_t.dtype)

        pooled = cond.pooled
        if pooled is None:
            pooled = self._encode_clip_pooled([""] * bs, grad=False)

        return self.transformer(
            hidden_states=x_t,
            timestep=t_norm,
            guidance=guid_arg,
            pooled_projections=pooled.to(device=x_t.device, dtype=x_t.dtype),
            encoder_hidden_states=cond.tokens.to(device=x_t.device, dtype=x_t.dtype),
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]

    def predict_cfg(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: TextCond,
        uncond: TextCond,
        scale: float,
    ) -> torch.Tensor:
        if getattr(self.transformer.config, "guidance_embeds", False):
            return self.predict(x_t, t, cond, guidance=scale)
        v_uncond = self.predict(x_t, t, uncond, guidance=None)
        v_cond = self.predict(x_t, t, cond, guidance=None)
        return v_uncond + scale * (v_cond - v_uncond)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        num_train = float(getattr(self.scheduler.config, "num_train_timesteps", 1000))
        t_t = t if torch.is_tensor(t) else torch.tensor(t, device=x0.device, dtype=torch.float32)
        sigma = t_t.to(device=x0.device, dtype=torch.float32) / num_train
        while sigma.ndim < x0.ndim:
            sigma = sigma.unsqueeze(-1)
        x_noisy = (1.0 - sigma) * x0.float() + sigma * noise.float()
        return x_noisy.to(dtype=x0.dtype)

    def timesteps(self, n_steps: int, *, size: int | None = None) -> torch.Tensor:
        sched = FlowMatchEulerDiscreteScheduler.from_config(self.scheduler.config)
        shape, _img_ids = self.default_packed_latent_shape(1, size=size)
        set_flux_scheduler_timesteps(sched, int(n_steps), self.device, image_seq_len=shape[1])
        return sched.timesteps

    @torch.no_grad()
    def denoise_to(
        self,
        t_index: int,
        cond: TextCond,
        seed: int,
        n_steps: int = 28,
        guidance_scale: float = 3.5,
        uncond: TextCond | None = None,
        size: int | None = None,
    ) -> torch.Tensor:
        bs = cond.tokens.shape[0]
        shape, img_ids = self.default_packed_latent_shape(bs, size=size)
        sched = FlowMatchEulerDiscreteScheduler.from_config(self.scheduler.config)
        set_flux_scheduler_timesteps(sched, int(n_steps), self.device, image_seq_len=shape[1])
        if uncond is None and not getattr(self.transformer.config, "guidance_embeds", False):
            uncond = self.encode([""] * bs, grad=False)

        cond_with_ids = TextCond(
            tokens=cond.tokens,
            pooled=cond.pooled,
            mask=cond.mask,
            eot_index=cond.eot_index,
            extras={**(cond.extras or {}), "img_ids": img_ids},
        )
        gen = torch.Generator("cpu").manual_seed(seed)
        latents = torch.randn(shape, generator=gen, dtype=self.dtype).to(self.device)

        for i, t in enumerate(sched.timesteps[:t_index]):
            if getattr(self.transformer.config, "guidance_embeds", False):
                v_pred = self.predict(latents, t, cond_with_ids, guidance=guidance_scale)
            else:
                assert uncond is not None
                uncond_with_ids = TextCond(
                    tokens=uncond.tokens,
                    pooled=uncond.pooled,
                    mask=uncond.mask,
                    eot_index=uncond.eot_index,
                    extras={**(uncond.extras or {}), "img_ids": img_ids},
                )
                v_pred = self.predict_cfg(latents, t, cond_with_ids, uncond_with_ids, guidance_scale)
            sig_cur = sched.sigmas[i].to(device=latents.device, dtype=torch.float32)
            sig_next = sched.sigmas[i + 1].to(device=latents.device, dtype=torch.float32)
            latents = (latents.float() + (sig_next - sig_cur) * v_pred.float()).to(dtype=latents.dtype)
        return latents

    @contextmanager
    def capture_attention(self, layers: list[str] | None = None) -> Iterator[dict[str, torch.Tensor]]:
        orig_procs = dict(self.transformer.attn_processors)
        captured: dict[str, torch.Tensor] = {}
        target_set = set(layers) if layers is not None else None
        new_procs = dict(orig_procs)
        for proc_key in orig_procs:
            if not proc_key.startswith("transformer_blocks."):
                continue
            layer_name = proc_key.removesuffix(".processor")
            if target_set is not None and layer_name not in target_set:
                continue
            new_procs[proc_key] = _FluxAttentionCaptureProcessor(captured, layer_name)
        self.transformer.set_attn_processor(new_procs)
        try:
            yield captured
        finally:
            self.transformer.set_attn_processor(orig_procs)

    @torch.no_grad()
    def sample(
        self,
        prompts: list[str],
        seeds: list[int],
        steps: int = 28,
        guidance_scale: float = 3.5,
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

        pipe = FluxPipeline(
            scheduler=self.scheduler,
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            text_encoder_2=self.text_encoder_2,
            tokenizer_2=self.tokenizer_2,
            transformer=self.transformer,
        )
        pipe.set_progress_bar_config(disable=True)

        images: list[Image.Image] = []
        for start in range(0, len(prompts), batch_size):
            end = start + batch_size
            chunk_prompts = prompts[start:end]
            chunk_seeds = seeds[start:end]
            gens = [torch.Generator("cpu").manual_seed(s) for s in chunk_seeds]
            gen_arg: torch.Generator | list[torch.Generator] = gens[0] if len(gens) == 1 else gens
            out = pipe(
                chunk_prompts,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                height=size,
                width=size,
                # schnell (no guidance embedding) is sampled with at most 256 T5 tokens
                max_sequence_length=self.max_sequence_length
                if self.transformer.config.guidance_embeds
                else min(self.max_sequence_length, 256),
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
