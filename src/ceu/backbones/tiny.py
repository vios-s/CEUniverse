# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline tiny random-init Stable Diffusion factories for fast CPU tests."""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
    PNDMScheduler,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    PreTrainedTokenizerFast,
    T5Config,
    T5EncoderModel,
)

from ceu.backbones.base import load_backbone
from ceu.backbones.flux_mmdit import FluxBackbone
from ceu.backbones.sd_unet import SDUNetBackbone
from ceu.spec import BackboneRef


def _build_offline_clip_tokenizer() -> CLIPTokenizer:
    chars = sorted(ByteLevel.alphabet())
    vocab: dict[str, int] = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for ch in chars:
        vocab[ch] = len(vocab)
        vocab[ch + "</w>"] = len(vocab)
    return CLIPTokenizer(vocab=vocab, merges=[], model_max_length=77)


def _build_offline_t5_tokenizer(max_length: int = 32) -> PreTrainedTokenizerFast:
    chars = sorted(ByteLevel.alphabet())
    vocab: dict[str, int] = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for ch in chars:
        vocab[ch] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.post_processor = TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        model_max_length=max_length,
    )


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


def save_tiny_sdxl(out_dir: str | Path, seed: int = 0) -> Path:
    """Create a complete, offline diffusers-layout tiny SDXL directory."""
    dest = Path(out_dir)
    if (dest / "model_index.json").is_file():
        return dest

    torch.manual_seed(seed)
    tok = _build_offline_clip_tokenizer()
    tok_2 = _build_offline_clip_tokenizer()
    tok_2.pad_token = "!</w>"  # SDXL's second tokenizer pads with another token than the first

    def text_config(hidden: int, layers: int) -> CLIPTextConfig:
        return CLIPTextConfig(
            hidden_size=hidden,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=layers,
            vocab_size=len(tok),
            max_position_embeddings=77,
            projection_dim=hidden,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )

    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 64),
        cross_attention_dim=32 + 48,
        attention_head_dim=(2, 4),
        transformer_layers_per_block=(1, 2),
        use_linear_projection=True,
        addition_embed_type="text_time",
        addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=6 * 8 + 48,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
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
        scaling_factor=0.13025,
    )
    pipe = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=CLIPTextModel(text_config(32, 3)),
        text_encoder_2=CLIPTextModelWithProjection(text_config(48, 4)),
        tokenizer=tok,
        tokenizer_2=tok_2,
        unet=unet,
        scheduler=EulerDiscreteScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1, timestep_spacing="leading"
        ),
        add_watermarker=False,
    )
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    pipe.save_pretrained(tmp)
    tmp.rename(dest)
    return dest


def save_tiny_flux(out_dir: str | Path, seed: int = 0) -> Path:
    """Create a complete, offline diffusers-layout tiny FLUX.1 MMDiT directory."""
    dest = Path(out_dir)
    if (dest / "model_index.json").is_file():
        return dest

    torch.manual_seed(seed)
    tok1 = _build_offline_clip_tokenizer()
    tok2 = _build_offline_t5_tokenizer(max_length=32)

    te1 = CLIPTextModel(
        CLIPTextConfig(
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            vocab_size=len(tok1),
            max_position_embeddings=77,
            bos_token_id=tok1.bos_token_id,
            eos_token_id=tok1.eos_token_id,
            pad_token_id=tok1.pad_token_id,
        )
    )
    te2 = T5EncoderModel(
        T5Config(
            vocab_size=len(tok2),
            d_model=32,
            d_kv=8,
            d_ff=64,
            num_layers=2,
            num_heads=4,
            pad_token_id=0,
            eos_token_id=1,
        )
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
        scaling_factor=0.3611,
        shift_factor=0.1159,
    )
    transformer = FluxTransformer2DModel(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=8,
        num_attention_heads=4,
        joint_attention_dim=32,
        pooled_projection_dim=32,
        axes_dims_rope=(2, 2, 4),
        guidance_embeds=True,
    )
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    pipe = FluxPipeline(
        scheduler=sched,
        vae=vae,
        text_encoder=te1,
        tokenizer=tok1,
        text_encoder_2=te2,
        tokenizer_2=tok2,
        transformer=transformer,
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    pipe.save_pretrained(tmp)
    tmp.rename(dest)
    return dest


def make_tiny_flux(out_dir: str | Path, seed: int = 0) -> FluxBackbone:
    """Create (if needed) and load a tiny FLUX.1 MMDiT backbone on CPU."""
    saved = save_tiny_flux(out_dir, seed=seed)
    ref = BackboneRef(id="tiny-flux", path=saved, dtype="float32")
    bb = load_backbone(ref, device="cpu")
    assert isinstance(bb, FluxBackbone)
    return bb
