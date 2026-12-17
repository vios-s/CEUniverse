# MIT License — Copyright (c) 2026 CEUniverse authors
"""EraseAnything (Enabling Concept Erasure in Rectified Flow Transformers), Gao et al., ICML 2025, arXiv:2412.20413.

Ported from github.com/tomguluson92/EraseAnything @67d8c0b (BSD-3-Clause):
``train_flux_lora.py`` (loop), ``utils/calc_loss.py`` (``calculate_upper_loss``, ``calculate_lower_loss``),
``utils/esd_utils.py`` (``latent_sample``), ``utils/infoNCE.py``, ``utils/find_token.py`` and ``lora_dataset.py``.

A rank-8 LoRA on ``add_k_proj`` and ``add_q_proj`` of the 19 dual-stream blocks is trained in alternating steps:
  - even steps erase: negative-guidance (ESD) velocity loss + attention on the keyword tokens in the last dual block;
  - odd steps preserve: flow matching on images of the prompt + reverse InfoNCE on the keyword's attention map.

Where the released code and the paper differ, the code is followed; docs/repro/eraseanything.md lists the cases.
Mosaic trains its LoRAs with ``train_concept_lora`` too.
"""
from __future__ import annotations

import logging
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FluxPipeline
from diffusers.models.transformers.transformer_flux import _get_qkv_projections, apply_rotary_emb
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file

from ceu.backbones.base import TextCond
from ceu.ops.lora import attach_peft_lora, extract_peft_lora_artifacts, merge_and_unload_peft_lora
from ceu.ops.params import snapshot_parameters_cpu
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": False,
    "preserve": True,
    "anchor": True,
}

TRAIN_TEXT_LENGTH = 256  # T5 tokens, max_sequence_length
SAMPLE_STEPS = 28
SAMPLE_GUIDANCE = 3.0  # rollouts and ESD calls (start_guidance)
TRAIN_GUIDANCE = 3.5  # flow matching and attention calls (guidance_scale)


class TrainHParams(BaseModel):
    """LoRA training settings shared by EraseAnything and Mosaic (config/config.yaml)."""

    model_config = ConfigDict(extra="forbid")

    lora_rank: int = Field(default=8, ge=1)  # alpha equals the rank
    iterations: int = Field(default=200, ge=1)
    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-5, ge=0.0)
    negative_guidance: float = Field(default=1.0, ge=0.0)
    lamb_esd: float = Field(default=1.0, ge=0.0)
    lamb_attn: float = Field(default=1e-3, ge=0.0)
    lamb_flow: float = Field(default=0.1, ge=0.0)
    lamb_nce: float = Field(default=0.1, ge=0.0)
    frozen_teacher: bool = False  # True: ESD targets come from the base model, as in the paper and in Mosaic
    num_images: int = Field(default=8, ge=1)  # base-model images for flow matching if no folder is given; paper: 6-10
    gradient_checkpointing: bool | None = None  # None: on, except on CPU. Saves memory, same gradients


class HParams(TrainHParams):
    """Task inputs. ``erase`` is the full training prompt, ``anchor`` the prompt without the concept, ``preserve``
    the irrelevant concepts of the contrastive loss (the authors ask an LLM for three)."""

    keyword: str | None = None  # the part of the prompt to erase; default: the whole prompt
    synonyms: list[str] = Field(default_factory=list)  # authors: all WordNet lemmas of the keyword; empty: the keyword
    image_dir: str | None = None  # images of the prompt; default: generated with the base model
    # The authors' released LoRA (diffusers format). If set, it is loaded as is: nothing is trained and erase, anchor and
    # preserve have no effect.
    pretrained_path: str | None = None


class _AttentionMap:
    """Runs the wrapped FLUX processor and also records its softmax weights [B, heads, L, L] (text tokens first)."""

    def __init__(self, inner: Any, maps: list[torch.Tensor]) -> None:
        self.inner = inner
        self.maps = maps

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, _, txt_q, txt_k, _ = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        heads = (-1, attn.head_dim)
        q = torch.cat([attn.norm_added_q(txt_q.unflatten(-1, heads)), attn.norm_q(q.unflatten(-1, heads))], dim=1)
        k = torch.cat([attn.norm_added_k(txt_k.unflatten(-1, heads)), attn.norm_k(k.unflatten(-1, heads))], dim=1)
        q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1).transpose(1, 2).float()
        k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1).transpose(1, 2).float()
        self.maps.append((q @ k.transpose(-2, -1) * attn.head_dim**-0.5).softmax(dim=-1))
        return self.inner(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)


@contextmanager
def last_dual_attention(backbone: Any) -> Iterator[list[torch.Tensor]]:
    """Record the attention maps of the last dual-stream block. Call backward inside, for gradient checkpointing."""
    attn = backbone.cross_attn_layers()[-1]
    inner, maps = attn.processor, []
    attn.set_processor(_AttentionMap(inner, maps))
    try:
        yield maps
    finally:
        attn.set_processor(inner)


def keyword_positions(tokenizer: Any, prompt: str, keyword: str, max_length: int) -> list[int]:
    """Positions in ``prompt`` of every T5 token of ``keyword`` (``get_word_index``)."""
    def ids(text: str) -> list[int]:
        return tokenizer(text, max_length=max_length, truncation=True).input_ids

    prompt_ids = ids(prompt)
    found = [j for w in ids(keyword) for j, p in enumerate(prompt_ids) if p == w]
    return found[:-1]  # the last match is the end token


def attention_loss(attn_map: torch.Tensor, positions: list[int]) -> torch.Tensor:
    """Sum over query and keyword tokens of the norm across heads."""
    return attn_map[..., sorted(set(positions))].norm(dim=(0, 1)).sum()


def contrastive_loss(
    center: torch.Tensor, synonym: torch.Tensor, irrelevant: list[torch.Tensor], positions: list[int], tau: float = 0.07
) -> torch.Tensor:
    """Reverse InfoNCE: move the keyword's attention (first head) away from the synonym's, towards irrelevant ones."""
    def feature(m: torch.Tensor) -> torch.Tensor:
        return F.normalize(m[:, 0][..., positions].float().mean(dim=-1), dim=-1)

    syn = feature(synonym)
    logits = torch.stack([(syn * feature(m)).sum(dim=-1) for m in (center, *irrelevant)], dim=-1) / tau
    return (logits[:, 0] - logits.logsumexp(dim=-1)).mean()


@torch.no_grad()
def rollout(backbone: Any, x: torch.Tensor, cond: TextCond, map_step: int | None = None) -> torch.Tensor:
    """``latent_sample``: the final latent, or the attention map at step ``map_step``.

    The authors draw 28 random timesteps but their scheduler still steps through its 1000-entry sigma table, so every
    step moves the latent by only 1/1000 and the result is still almost pure noise. Their trainer does the same.
    """
    timesteps = 1000.0 * torch.randn(SAMPLE_STEPS, device=x.device).sigmoid().sort(descending=True).values
    for i, t in enumerate(timesteps):
        if i == map_step:
            with last_dual_attention(backbone) as maps:
                backbone.predict(x, t, cond, guidance=SAMPLE_GUIDANCE)
            return maps[0]
        v = backbone.predict(x, t, cond, guidance=SAMPLE_GUIDANCE)
        x = (x.float() - 1e-3 * v.float()).to(x.dtype)
    return x


@torch.no_grad()
def _image_posteriors(backbone: Any, prompt: str, image_dir: str | Path | None, n: int, seed: int) -> list[Any]:
    """VAE posteriors of the images in ``image_dir``, or of ``n`` images of ``prompt`` from the base model."""
    if backbone.vae is None:
        raise ValueError("EraseAnything training needs the VAE of the base model.")
    px = min(512, int(backbone.vae.config.sample_size))
    if image_dir is not None:
        images = [Image.open(p) for p in sorted(Path(image_dir).iterdir()) if p.is_file()]
    else:
        images = backbone.sample(
            [prompt] * n, [seed + i for i in range(n)], steps=SAMPLE_STEPS, guidance_scale=TRAIN_GUIDANCE, size=px
        )
    if not images:
        raise ValueError(f"No training images in {image_dir}")
    out = []
    for im in images:
        im = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (px, px), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].to(backbone.device) / 127.5 - 1.0
        out.append(backbone.vae.encode(x.to(backbone.dtype)).latent_dist)
    return out


def train_concept_lora(
    backbone: Any,
    hp: TrainHParams,
    *,
    prompt: str,
    anchor: str,
    keyword: str,
    synonyms: list[str],
    irrelevant: list[str],
    image_dir: str | Path | None,
    seed: int,
) -> tuple[nn.Module, dict[str, float]]:
    """Train one concept LoRA. Returns the PEFT-wrapped transformer; ``backbone`` keeps the unwrapped one."""
    if keyword not in prompt:
        raise ValueError(f"The keyword {keyword!r} must occur in the training prompt {prompt!r}.")
    if not irrelevant:
        raise ValueError("The contrastive loss needs irrelevant concepts: list them in spec.preserve.")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    for mod in (*backbone.text_encoders(), backbone.vae, backbone.transformer):
        if mod is not None:
            mod.eval().requires_grad_(False)

    base, text_length = backbone.transformer, backbone.max_sequence_length
    backbone.max_sequence_length = min(text_length, TRAIN_TEXT_LENGTH)
    use_gc = hp.gradient_checkpointing if hp.gradient_checkpointing is not None else backbone.device.type != "cpu"
    try:
        posteriors = _image_posteriors(backbone, prompt, image_dir, hp.num_images, seed)
        peft_tr = attach_peft_lora(
            base,
            target_modules=["attn.add_k_proj", "attn.add_q_proj"],
            rank=hp.lora_rank,
            lora_alpha=hp.lora_rank,
            init_lora_weights="gaussian",
        )
        backbone.transformer = peft_tr
        if use_gc:
            base.enable_gradient_checkpointing()
        params = [p for p in peft_tr.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=hp.lr, weight_decay=hp.weight_decay)
        shape, img_ids = backbone.default_packed_latent_shape(1)

        def encode(text: str) -> TextCond:
            cond = backbone.encode([text])
            cond.extras["img_ids"] = img_ids
            return cond

        def noise() -> torch.Tensor:
            return torch.randn(shape, device=backbone.device, dtype=backbone.dtype)

        anchor_cond = encode(anchor)
        irrelevant_conds = [encode(c) for c in irrelevant]
        t = torch.zeros(1)
        order: list[int] = []
        last: dict[str, float] = {}

        for step in range(hp.iterations):
            order = order or rng.sample(range(len(posteriors)), len(posteriors))
            x0 = posteriors[order.pop()].sample()
            x0 = (x0 - backbone.vae.config.shift_factor) * backbone.vae.config.scaling_factor
            x0 = FluxPipeline._pack_latents(x0, *x0.shape).to(backbone.dtype)

            text = prompt
            if rng.random() >= 0.1:
                words = prompt.split(" ")
                rng.shuffle(words)
                text = " ".join(words)
            synonym = rng.choice(synonyms or [keyword])
            positions = keyword_positions(backbone.tokenizer_2, text, keyword, backbone.max_sequence_length)
            if not positions:
                raise RuntimeError(f"Keyword {keyword!r} was not found among the T5 tokens of {text!r}.")
            if rng.random() >= 0.5:  # the positions stay those of the keyword, as upstream
                text = text.replace(keyword, synonym)
            cond = encode(text)

            if step % 2 == 0:
                t = torch.randint(1000, (1,), device=backbone.device)  # also used by the next, preserving step
                z = rollout(backbone, noise(), cond)
                with torch.no_grad(), peft_tr.disable_adapter() if hp.frozen_teacher else nullcontext():
                    v_anchor = backbone.predict(z, t, anchor_cond, guidance=SAMPLE_GUIDANCE).float()
                    v_erase = backbone.predict(z, t, cond, guidance=SAMPLE_GUIDANCE).float()
                v = backbone.predict(z, t, cond, guidance=SAMPLE_GUIDANCE).float()
                loss_esd = F.mse_loss(v, v_anchor - hp.negative_guidance * (v_erase - v_anchor))
                (hp.lamb_esd * loss_esd).backward()  # one graph at a time saves memory
                with last_dual_attention(backbone) as maps:
                    backbone.predict(backbone.add_noise(x0, noise(), t), t, cond, guidance=TRAIN_GUIDANCE)
                    loss_attn = attention_loss(maps[0], positions)
                    (hp.lamb_attn * loss_attn).backward()
                last |= {"loss_esd": loss_esd.item(), "loss_attn": loss_attn.item()}
            else:
                start, map_step = noise(), rng.randrange(SAMPLE_STEPS)
                syn_map, *irr_maps = (
                    rollout(backbone, start, c, map_step) for c in (encode(synonym), *irrelevant_conds)
                )
                eps = noise()
                with last_dual_attention(backbone) as maps:
                    v = backbone.predict(backbone.add_noise(x0, eps, t), t, cond, guidance=TRAIN_GUIDANCE).float()
                    loss_flow = F.mse_loss(v, eps.float() - x0.float())
                    loss_nce = contrastive_loss(maps[0], syn_map, irr_maps, positions)
                    (hp.lamb_flow * loss_flow + hp.lamb_nce * loss_nce).backward()
                last |= {"loss_flow": loss_flow.item(), "loss_nce": loss_nce.item()}
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    finally:
        if use_gc:
            base.disable_gradient_checkpointing()
        backbone.transformer, backbone.max_sequence_length = base, text_length
    return peft_tr, last


def read_lora(path: str | Path) -> dict[str, torch.Tensor]:
    """A FLUX LoRA of one rank without alpha values, keyed by transformer module name."""
    state = {k.removeprefix("base_model.model.").removeprefix("transformer."): v for k, v in load_file(path).items()}
    ranks = {v.shape[0] for k, v in state.items() if k.endswith(".lora_A.weight")}
    if len(ranks) != 1 or any("alpha" in k for k in state):
        raise ValueError(f"Expected a LoRA of one rank without alpha values in {path}, got ranks {sorted(ranks)}.")
    return state


def lora_config(state: dict[str, torch.Tensor]) -> LoraConfig:
    downs = {k.removesuffix(".lora_A.weight"): v.shape[0] for k, v in state.items() if k.endswith(".lora_A.weight")}
    rank = next(iter(downs.values()))
    return LoraConfig(r=rank, lora_alpha=rank, target_modules=sorted(downs))


def _load_released_lora(backbone: Any, path: str) -> nn.Module:
    state = read_lora(path)
    peft_tr = get_peft_model(backbone.transformer, lora_config(state))
    res = set_peft_model_state_dict(peft_tr, {f"base_model.model.{k}": v for k, v in state.items()})
    if res.unexpected_keys:
        raise RuntimeError(f"LoRA keys do not fit the transformer: {res.unexpected_keys[:3]}")
    if len(extract_peft_lora_artifacts(peft_tr)[0]) != len(state):
        raise RuntimeError(f"Not all {len(state)} LoRA tensors of {path} were loaded.")
    return peft_tr


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train (or load) the LoRA and export it, together with the merged weights."""
    t0 = time.perf_counter()
    before_cpu = snapshot_parameters_cpu(backbone)
    if hp.pretrained_path is not None:
        peft_tr, metrics = _load_released_lora(backbone, hp.pretrained_path), {"released_weights": True}
    else:
        anchor = spec.anchor if isinstance(spec.anchor, str) else (spec.anchor or [""])[0]
        peft_tr, metrics = train_concept_lora(
            backbone,
            hp,
            prompt=spec.erase[0],
            anchor=anchor,
            keyword=hp.keyword or spec.erase[0],
            synonyms=hp.synonyms,
            irrelevant=spec.preserve,
            image_dir=hp.image_dir,
            seed=spec.seed,
        )
    lora_sd, lora_cfg = extract_peft_lora_artifacts(peft_tr)
    backbone.transformer, edited = merge_and_unload_peft_lora(peft_tr, before_cpu, prefix="transformer.")
    backbone.transformer.eval()
    logger.info("EraseAnything complete | %s edited=%d", metrics, len(edited))
    return {
        "edited": edited,
        "lora_state_dict": lora_sd,
        "lora_config": lora_cfg,
        "metrics": {
            **metrics,
            "n_lora_tensors": len(lora_sd),
            "n_merged_edited_keys": len(edited),
            "wall_s": round(time.perf_counter() - t0, 2),
        },
    }
