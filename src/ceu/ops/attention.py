# MIT License — Copyright (c) 2026 CEUniverse authors
"""Differentiable cross/self-attention map capture processors for concept erasure."""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn as nn
from diffusers.models.transformers.transformer_flux import (
    _get_qkv_projections,
    apply_rotary_emb,
)


class DifferentiableAttentionCaptureProcessor:
    """Attention processor storing differentiable attention_probs [B, heads, Q, K] in storage."""

    def __init__(self, storage: dict[str, torch.Tensor], layer_name: str) -> None:
        self.storage = storage
        self.layer_name = layer_name

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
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
            hidden_states.shape[1]
            if encoder_hidden_states is None
            else encoder_hidden_states.shape[1]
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
        self.storage[self.layer_name] = attention_probs.view(
            batch_size, attn.heads, q_len, k_len
        )

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states / attn.rescale_output_factor


@contextmanager
def capture_differentiable_attention(
    unet: nn.Module,
    *,
    cross_only: bool = True,
    layers: list[str] | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Temporarily capture differentiable per-head attention_probs across UNet attention layers."""
    orig_procs = dict(unet.attn_processors)
    captured: dict[str, torch.Tensor] = {}
    target_set = set(layers) if layers is not None else None
    new_procs = dict(orig_procs)

    for proc_key in orig_procs:
        if cross_only and "attn2" not in proc_key:
            continue
        layer_name = proc_key.removesuffix(".processor")
        if target_set is not None and layer_name not in target_set:
            continue
        new_procs[proc_key] = DifferentiableAttentionCaptureProcessor(captured, layer_name)

    unet.set_attn_processor(new_procs)
    try:
        yield captured
    finally:
        unet.set_attn_processor(orig_procs)


class DifferentiableFluxAttentionCaptureProcessor:
    """Explicit-softmax FLUX processor capturing differentiable [B, H, L_img, L_txt] maps."""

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

        q_t = query.permute(0, 2, 1, 3).to(torch.float32)
        k_t = key.permute(0, 2, 1, 3).to(torch.float32)
        v_t = value.permute(0, 2, 1, 3).to(torch.float32)

        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) / math.sqrt(float(attn.head_dim))
        if attention_mask is not None:
            scores = scores + attention_mask.to(dtype=scores.dtype)
        probs = torch.softmax(scores, dim=-1)

        if encoder_hidden_states is not None and txt_len > 0:
            # Clone/contiguous slice releases the full [B, H, L_all, L_all] softmax storage while preserving grads.
            self.storage[self.layer_name] = probs[:, :, txt_len:, :txt_len].contiguous()

        out = torch.matmul(probs, v_t).permute(0, 2, 1, 3).flatten(2, 3).to(query.dtype)
        if encoder_hidden_states is not None:
            enc_out, img_out = out.split_with_sizes(
                [encoder_hidden_states.shape[1], out.shape[1] - encoder_hidden_states.shape[1]],
                dim=1,
            )
            img_out = attn.to_out[0](img_out.contiguous())
            img_out = attn.to_out[1](img_out)
            enc_out = attn.to_add_out(enc_out.contiguous())
            return img_out, enc_out
        return out


@contextmanager
def capture_flux_cross_attention(
    transformer: nn.Module,
    *,
    layers: list[str] | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Temporarily capture differentiable [B, H, L_img, L_txt] maps across FLUX dual-stream blocks."""
    base_tr = transformer.get_base_model() if hasattr(transformer, "get_base_model") else transformer
    orig_procs = dict(base_tr.attn_processors)
    captured: dict[str, torch.Tensor] = {}
    target_set = set(layers) if layers is not None else None
    new_procs = dict(orig_procs)

    for proc_key in orig_procs:
        if not proc_key.startswith("transformer_blocks."):
            continue
        layer_name = proc_key.removesuffix(".processor")
        if target_set is not None and layer_name not in target_set:
            continue
        new_procs[proc_key] = DifferentiableFluxAttentionCaptureProcessor(captured, layer_name)

    base_tr.set_attn_processor(new_procs)
    try:
        yield captured
    finally:
        base_tr.set_attn_processor(orig_procs)
