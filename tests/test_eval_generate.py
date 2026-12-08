# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for atomic evaluation image generation, sharding, and delta loading."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ceu.eval.generate import generate, load_eval_backbone, shard_items
from ceu.eval.prompts import PromptItem
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec


def test_shard_items_partition() -> None:
    items = [PromptItem(id=str(i), prompt=f"p{i}", seed=i) for i in range(5)]
    s0 = shard_items(items, 0, 2)
    s1 = shard_items(items, 1, 2)
    assert [x.id for x in s0] == ["0", "2", "4"]
    assert [x.id for x in s1] == ["1", "3"]


def test_eval_generate_with_delta_and_sharding(tiny_dir: Path, tmp_path: Path) -> None:
    # Create a UCE delta on tiny model
    uce_out = tmp_path / "uce_run"
    run_spec(
        RunSpec(
            method="uce",
            backbone=BackboneRef(id="tiny", path=tiny_dir, dtype="float32"),
            erase=["cat"],
            device="cpu",
            out_dir=uce_out,
        )
    )

    items = [
        PromptItem(id="a", prompt="a cat", seed=1, guidance=3.0),
        PromptItem(id="b", prompt="a dog", seed=2, guidance=3.0),
        PromptItem(id="c", prompt="a bird", seed=3, guidance=5.0),
    ]
    bb = load_eval_backbone(tiny_dir, delta_dir=uce_out, dtype="float32", device="cpu")
    gen_out = tmp_path / "gen_shard0"
    manifest = generate(
        bb,
        items,
        gen_out,
        steps=2,
        guidance=4.0,
        size=16,
        batch_size=2,
        shard=(0, 2),
        prompt_file_sha256="deadbeef",
        delta_dir=uce_out,
    )
    assert manifest["n_images"] == 2
    assert manifest["model"]["delta_sha256"] is not None
    assert (gen_out / "EVAL_DONE.json").is_file()
    assert (gen_out / "images" / "a.png").is_file()
    assert (gen_out / "images" / "c.png").is_file()
    assert not (gen_out / "images" / "b.png").exists()

    lines = [json.loads(l) for l in (gen_out / "records.jsonl").read_text().splitlines() if l.strip()]
    assert len(lines) == 2
    assert Image.open(gen_out / "images" / "a.png").size == (16, 16)
    assert np.asarray(Image.open(gen_out / "images" / "a.png")).shape == (16, 16, 3)
