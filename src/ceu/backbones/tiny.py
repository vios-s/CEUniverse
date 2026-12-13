# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline tiny random-init Stable Diffusion factories for fast CPU tests."""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from diffusers import AutoencoderKL, PNDMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from tokenizers.pre_tokenizers import ByteLevel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from ceu.backbones.base import load_backbone
from ceu.backbones.sd_unet import SDUNetBackbone
from ceu.spec import BackboneRef


def _build_offline_clip_tokenizer() -> CLIPTokenizer:
    chars = sorted(ByteLevel.alphabet())
    vocab: dict[str, int] = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for ch in chars:
        vocab[ch] = len(vocab)
        vocab[ch + "</w>"] = len(vocab)
    return CLIPTokenizer(vocab=vocab, merges=[], model_max_length=77)


def save_tiny_sd(out_dir: str | Path, seed: int = 0) -> Path:
    """Create a complete, offline diffusers-layout tiny SD1.x directory."""
    dest = Path(out_dir)
    if (dest / "model_index.json").is_file():
        return dest

    torch.manual_seed(seed)
    tok = _build_offline_clip_tokenizer()
    vocab_size = len(tok)

    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 64),
        cross_attention_dim=32,
        attention_head_dim=4,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        norm_num_groups=8,
    )
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 16),
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        layers_per_block=1,
        norm_num_groups=8,
        sample_size=16,
    )
    te = CLIPTextModel(
        CLIPTextConfig(
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            vocab_size=vocab_size,
            max_position_embeddings=77,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    )
    sched = PNDMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        prediction_type="epsilon",
        skip_prk_steps=True,
        steps_offset=1,
        set_alpha_to_one=False,
    )
    pipe = StableDiffusionPipeline(
        vae=vae,
        text_encoder=te,
        tokenizer=tok,
        unet=unet,
        scheduler=sched,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    pipe.save_pretrained(tmp)
    tmp.rename(dest)
    return dest


def make_tiny_sd(out_dir: str | Path, seed: int = 0) -> SDUNetBackbone:
    """Create (if needed) and load a tiny SD1.x backbone on CPU."""
    saved = save_tiny_sd(out_dir, seed=seed)
    ref = BackboneRef(id="tiny-sd", path=saved, dtype="float32")
    bb = load_backbone(ref, device="cpu")
    assert isinstance(bb, SDUNetBackbone)
    return bb
