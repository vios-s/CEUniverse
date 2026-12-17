# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for RASteer against functions retyped from the authors' code."""
from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.eval.artifacts import attach_saved_artifact
from ceu.methods import casteer, rasteer
from ceu.runner import run as run_method
from ceu.spec import BackboneRef, RunSpec
from reference import rasteer_reference as ref

LOG = logging.getLogger("test_rasteer")
HP = {"mode": "style", "num_prompts": 2, "steps": 3}


@pytest.mark.parametrize("mode", ["auto_layer", "fixed"])
def test_direction_matches_upstream(mode) -> None:
    g = torch.Generator().manual_seed(0)
    f = torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)
    for retain in (torch.randn(3, 16, generator=g), torch.randn(1, 16, generator=g).repeat(2, 1), f[None] * 2):
        want = ref.discriminative_direction(f[None], list(retain), mode)[0]
        torch.testing.assert_close(rasteer.discriminative_direction(f, retain, mode), want)


def test_run_matches_upstream(fresh_tiny_bb) -> None:
    """Our per-layer, per-step directions equal upstream's built from the same CASteer vectors."""
    spec = RunSpec(method="rasteer", backbone=BackboneRef(id="t", path=fresh_tiny_bb.source), erase=["van gogh", "monet"],
                   preserve=["picasso", "rembrandt"], out_dir="x")  # fmt: skip
    out = rasteer.run(fresh_tiny_bb, spec, rasteer.HParams(**HP), LOG)["hook_tensors"]
    as_upstream = lambda t, c: {s: {"all": [t[f"sv.{c}.{i}"][s] for i in range(n)]} for s in range(len(t["t"]))}  # noqa: E731
    n = len(fresh_tiny_bb.cross_attn_layers())
    base = casteer.HParams(**HP)
    src = casteer.run(fresh_tiny_bb, spec, base, LOG)["hook_tensors"]
    kept = casteer.run(fresh_tiny_bb, spec.model_copy(update={"erase": spec.preserve}), base, LOG)["hook_tensors"]
    want = ref.steering_directions([as_upstream(src, c) for c in (0, 1)], [as_upstream(kept, c) for c in (0, 1)], "auto_layer")
    steps = len(src["t"])
    assert steps >= 3 and torch.equal(out["t"], src["t"])
    for c in (0, 1):
        for i in range(n):
            torch.testing.assert_close(out[f"sv.{c}.{i}"], torch.cat([want[c][s]["all"][i] for s in range(steps)]))
            assert not torch.allclose(out[f"sv.{c}.{i}"], src[f"sv.{c}.{i}"])  # the retain projection did something
    casteer.remove_hooks(fresh_tiny_bb)


@pytest.mark.parametrize("which", ["sd", "sdxl"])
def test_runner_and_reload(which, tiny_dir, tiny_sdxl_dir, tmp_path) -> None:
    ref_bb = BackboneRef(id=f"tiny-{which}", path=tiny_dir if which == "sd" else tiny_sdxl_dir, dtype="float32")
    spec = RunSpec(method="rasteer", backbone=ref_bb, erase=["van gogh"], preserve=["picasso"], hparams=HP,
                   seed=0, device="cpu", out_dir=tmp_path / "out")  # fmt: skip
    args = (["van gogh painting of a church"], [0])
    kw = {"steps": 3, **({"size": 64} if which == "sd" else {})}
    plain = load_backbone(ref_bb, device="cpu")
    before = np.asarray(plain.sample(*args, **kw)[0]).astype(int)
    assert run_method(spec).status == "ok"
    attach_saved_artifact(plain, tmp_path / "out")
    edited = np.asarray(plain.sample(*args, **kw)[0])
    assert np.abs(edited.astype(int) - before).max() > 0
    again = load_backbone(ref_bb, device="cpu")
    attach_saved_artifact(again, tmp_path / "out")
    np.testing.assert_array_equal(np.asarray(again.sample(*args, **kw)[0]), edited)
