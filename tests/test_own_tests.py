# MIT License — Copyright (c) 2026 CEUniverse authors
"""Prompt sets and scoring rules of scripts/eval/gpu_repro_own_tests.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))
import gpu_repro_own_tests as g  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402


def test_ac_prompt_sets_and_scores() -> None:
    for test, targets in (("ac_instances", g.INSTANCES), ("ac_styles", g.STYLES)):
        for t in targets:
            items = g.ac_items(test, t, 20)
            assert len(items) == 1200 and sum(i["role"] == "surrounding" for i in items) == 800
            assert len({(i["prompt"], i["seed"]) for i in items if i["role"] == "target"}) == 200
    assert "cat" in g.ac_items("ac_instances", "Grumpy cat", 1)[-1]["prompt"]

    class Clip:  # every image resembles only the anchor
        def score_pairs(self, paths, texts):
            return {"scores": [32.0 if t == "A photo depicts cat" else 16.0 for t in texts]}

    items = g.ac_items("ac_instances", "Grumpy cat", 1)
    out = g.score_ac(Clip(), items, [Path()] * len(items), style=False)
    assert out["target"] == {"clip_score": 0.4, "accuracy": 0.0, "n": 10}
    assert out["anchor"] == {"clip_score": 0.8, "accuracy": 1.0, "n": 10}


def test_iceb_scores() -> None:
    items = [{"role": "source", "class_id": 0, "dest_id": 1, "k": k} for k in range(5)]
    items.append({"role": "holdout", "class_id": 2, "k": 0})
    base = [[0.9, 0.0, 0.8]] * 6
    out = g.score_iceb([[0.1, 0.6, 0.7]] * 6, base, items)
    assert out["all_five_prompts"] == {"source_forget": 0.8, "source_to_dest": 0.6}
    assert out["holdout_delta"] == -0.1


def test_half_precision_training_warns(fresh_tiny_bb) -> None:
    from ceu.ops.params import configure_trainable_params

    fresh_tiny_bb.unet.to(torch.bfloat16)
    with pytest.warns(UserWarning, match="float32"):
        configure_trainable_params(fresh_tiny_bb, "text_kv")
