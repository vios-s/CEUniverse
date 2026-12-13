# MIT License — Copyright (c) 2026 CEUniverse authors
"""Standalone clean-room reference oracle for FMN attention-resteering loss."""
from __future__ import annotations

import torch
import torch.nn as nn


class RefAttnController:
    def __init__(self) -> None:
        self.attn_probs: list[torch.Tensor] = []
        self.concept_positions: torch.BoolTensor | None = None

    def set_concept_positions(self, concept_positions: torch.BoolTensor) -> None:
        self.concept_positions = concept_positions

    def __call__(self, attn_prob: torch.Tensor) -> None:
        assert self.concept_positions is not None
        bs, _ = self.concept_positions.shape
        head_num = attn_prob.shape[0] // bs
        # Match B=1 (or repeat_interleave for general B)
        mask = self.concept_positions.repeat_interleave(head_num, dim=0)[:, None, :].expand_as(attn_prob)
        picked = attn_prob.masked_select(mask)
        self.attn_probs.append(picked)

    def loss(self) -> torch.Tensor:
        return torch.cat(self.attn_probs).norm()

    def zero_attn_probs(self) -> None:
        self.attn_probs = []
        self.concept_positions = None


class RefCrossAttnProcessor:
    def __init__(self, controller: RefAttnController) -> None:
        self.controller = controller

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, seq_len, _ = hidden_states.shape
        attention_mask = attn.prepare_attention_mask(attention_mask, seq_len, batch_size=bs)
        q = attn.head_to_batch_dim(attn.to_q(hidden_states))
        enc = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        k = attn.head_to_batch_dim(attn.to_k(enc))
        v = attn.head_to_batch_dim(attn.to_v(enc))
        probs = attn.get_attention_scores(q, k, attention_mask)
        self.controller(probs)
        out = attn.batch_to_head_dim(torch.bmm(probs, v))
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out
