# MIT License — Copyright (c) 2026 CEUniverse authors
"""Retyped from Atmyre/CASteer @135912a (README: MIT): core/controller.py, core/vector_dump.py and the SD part of
core/diffusion_steering.py, without warnings and the SANA branch."""
from __future__ import annotations

from collections import defaultdict

import torch


class Collector:
    """``CrossAttentionOutputStatsCollector`` with ``TokenAggregationMode.AVERAGE`` and the counting of ``VectorControl``."""

    def __init__(self) -> None:
        self.num_attn_layers = 0
        self.reset()
        self._cnt = defaultdict(lambda: defaultdict(list))
        self._m = defaultdict(lambda: defaultdict(list))

    def reset(self) -> None:
        self._diffusion_step = 0
        self._current_attn_layer = 0
        self._current_position = defaultdict(int)

    def __call__(self, vector, place):
        block_index = self._current_position[place]
        self.forward(vector, self._diffusion_step, place, block_index)
        self._current_position[place] += 1
        self._current_attn_layer += 1
        if self._current_attn_layer == self.num_attn_layers:
            self._current_attn_layer = 0
            self._current_position = defaultdict(int)
            self._diffusion_step += 1
        return vector

    def forward(self, vector, step, place, block_index):
        b = vector.shape[0]
        vec = vector[slice(b // 2, None) if b > 1 else slice(None)].permute(2, 0, 1, 3)
        vec = torch.mean(vec.reshape(vec.shape[0], -1, vec.shape[-1]).float(), dim=1, keepdim=True)
        count, m = vec.shape[1], torch.sum(vec, dim=1)
        if len(self._cnt[step][place]) <= block_index:
            self._cnt[step][place].append(count)
            self._m[step][place].append(m)
        else:
            self._cnt[step][place][block_index] += count
            self._m[step][place][block_index] += m

    @property
    def means(self):
        return {
            s: {p: [m / c for m, c in zip(self._m[s][p], self._cnt[s][p])] for p in self._m[s]} for s in self._m
        }


def register(unet, control):
    """``HookManager._register_hooks_recursive`` for SD UNets."""
    hooks, count = [], 0
    for name, module in unet.named_children():
        place = "down" if "down" in name else "up" if "up" in name else "mid" if "mid" in name else None
        if place is None:
            continue
        for _, sub in module.named_modules():
            if sub.__class__.__name__ == "BasicTransformerBlock":
                hooks.append(sub.attn2.register_forward_hook(lambda m, i, o, p=place: control(o[..., None, :], p)[..., 0, :]))
                count += 1
    control.num_attn_layers = count
    return hooks


def steering_vectors(pos_means, neg_means):
    """``estimate_steering_vectors.compute_steering_vectors``."""
    out = {}
    for step in pos_means:
        out[step] = {}
        for place in pos_means[step]:
            out[step][place] = []
            for p, n in zip(pos_means[step][place], neg_means[step][place]):
                sv = p - n
                out[step][place].append(sv / sv.norm(dim=-1, keepdim=True).clamp(min=1e-8))
    return out


def steer_with_clipping(vector, b, strength, intermediate_clipping=True):
    """``CrossAttentionOutputSteering.steer_with_clipping`` on ``[batch, seq, heads, dim]``."""
    batch, seq, heads, dim = vector.shape
    b_norm = b / torch.linalg.norm(b, dim=-1, keepdim=True)
    reshaped = vector.reshape(-1, heads, dim).transpose(0, 1)
    scores = (reshaped @ b_norm.unsqueeze(-1)).transpose(0, 1).reshape(batch, -1, heads, 1)
    if intermediate_clipping:
        scores = torch.where(scores > 0, scores, 0)
    return vector + -strength * scores * b_norm
