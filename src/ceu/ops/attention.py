# MIT License — Copyright (c) 2026 CEUniverse authors
"""Differentiable cross/self-attention map capture processors for concept erasure."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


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
