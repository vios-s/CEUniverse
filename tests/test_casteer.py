# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for CASteer against functions retyped from the authors' code."""
from __future__ import annotations

import logging

import torch

from ceu.methods import casteer
from reference import casteer_reference as ref

LOG = logging.getLogger("test_casteer")


def test_vectors_match_upstream(fresh_tiny_bb) -> None:
    """Every step's vectors equal upstream's, from images sampled with guidance."""
    pos, neg = casteer.prompt_pairs("van gogh", "style", 3)
    pipe = fresh_tiny_bb._pipeline()
    pipe.set_progress_bar_config(disable=True)
    means = []
    for prompts in (pos, neg):
        stats = ref.Collector()
        hooks = ref.register(fresh_tiny_bb.unet, stats)
        for p in prompts:
            pipe(p, num_inference_steps=4, generator=torch.Generator("cpu").manual_seed(0))
            stats.reset()
        for h in hooks:
            h.remove()
        means.append(stats.means)
    theirs = ref.steering_vectors(*means)
    (ts, p_means), (_, n_means) = (casteer.layer_means(fresh_tiny_bb, x, 4, 7.5) for x in (pos, neg))
    assert len(p_means) == len(theirs) == 5 and ts[1] == ts[2]  # PNDM calls the UNet twice at one timestep
    for step in range(5):
        want = [v[0] for place in ("down", "up", "mid") for v in theirs[step].get(place, [])]
        assert len(want) == len(p_means[step]) > 0
        for p, n, w in zip(p_means[step], n_means[step], want):
            torch.testing.assert_close((p - n) / (p - n).norm(), w, atol=1e-4, rtol=1e-4)


def test_steering_matches_upstream(fresh_tiny_bb) -> None:
    layers = fresh_tiny_bb.cross_attn_layers()
    dims = [m.to_out[0].out_features for m in layers]
    tensors = {f"sv.0.{i}": torch.nn.functional.normalize(torch.randn(2, d), dim=-1) for i, d in enumerate(dims)}
    tensors["t"] = torch.tensor([900.0, 100.0])
    for clip in (True, False):
        casteer.attach(fresh_tiny_bb, {"strength": 2.0, "intermediate_clipping": clip, "n_concepts": 1}, tensors)
        out = torch.randn(4, 5, dims[0])
        pick = next(iter(fresh_tiny_bb.unet._forward_pre_hooks.values()))
        pick(fresh_tiny_bb.unet, (None, torch.tensor(150)), {})  # nearest stored step: the second
        hook = next(iter(layers[0]._forward_hooks.values()))
        res = hook(layers[0], (), out)
        want = ref.steer_with_clipping(out[2:, :, None], tensors["sv.0.0"][1], 2.0, clip)[:, :, 0]
        torch.testing.assert_close(res[:2], out[:2])
        torch.testing.assert_close(res[2:], want)
    casteer.remove_hooks(fresh_tiny_bb)
    assert not layers[0]._forward_hooks
