# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for offline tiny SD1.x model creation, reloading, and shapes."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.backbones.tiny import make_tiny_sd
from ceu.spec import BackboneRef


def test_tiny_dir_layout_and_reload(tiny_dir: Path) -> None:
    idx = json.loads((tiny_dir / "model_index.json").read_text())
    assert idx["_class_name"] == "StableDiffusionPipeline"
    for sub in ("unet", "text_encoder", "tokenizer", "scheduler", "vae"):
        assert (tiny_dir / sub).is_dir()

    bb1 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb2 = make_tiny_sd(tiny_dir, seed=0)
    c1 = bb1.encode(["a photo of a cat", ""]).tokens
    c2 = bb2.encode(["a photo of a cat", ""]).tokens
    assert torch.allclose(c1, c2)


def test_tiny_tokenizer_and_forward_shapes(tiny_bb) -> None:
    prompts = ["andy warhol", "", "a photo of a cat"]
    c1 = tiny_bb.encode(prompts)
    c2 = tiny_bb.encode(prompts)
    assert torch.equal(c1.mask, c2.mask)
    assert c1.tokens.shape == (3, 77, 32)
    assert c1.mask.shape == (3, 77)
    assert c1.eot_index.shape == (3,)
    # Empty prompt has BOS + EOS -> mask sum = 2, eot_index = 1
    assert int(c1.mask[1].sum().item()) == 2
    assert int(c1.eot_index[1].item()) == 1

    x = torch.randn(3, 4, 8, 8)
    t = torch.tensor([100, 200, 300], dtype=torch.long)
    out = tiny_bb.predict(x, t, c1)
    assert out.shape == (3, 4, 8, 8)
