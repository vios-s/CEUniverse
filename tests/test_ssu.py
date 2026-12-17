# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SSU against functions retyped from the authors' code, and a run through the runner on SD and SDXL."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.eval.artifacts import attach_saved_artifact
from ceu.methods import ssu
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec
from reference import ssu_reference as ref

SHAPES = [(6, 5), (7,), (3, 2, 4)]


def _fishers(seed: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    return ([torch.rand(s, generator=g) ** 3 for s in SHAPES], [torch.rand(s, generator=g) ** 3 for s in SHAPES])


@pytest.mark.parametrize("variant", ["ratio", "difference", "both"])
def test_mask_matches_upstream(variant: str) -> None:
    f, r = _fishers(0)
    ours = torch.cat(ssu.fisher_mask(f, r, 0.1, 0.7, variant))
    assert torch.equal(ours, ref.build_mask_from_fisher(f, r, 0.1, 0.7, variant))
    assert int(ours.sum()) == int(0.1 * ours.numel())


def test_sdxl_mask_matches_upstream() -> None:
    f, r = _fishers(1)
    r[0][0, 0] = 0.0  # the clamp before the log
    ours = torch.cat(ssu.fisher_mask(f, r, 0.5, log_ratio=True))
    assert torch.equal(ours, ref.build_mask_sdxl_dual_fisher(f, r, 0.5))


@pytest.mark.parametrize("collinear", [False, True])
def test_nash_update_matches_upstream(collinear: bool) -> None:
    g = torch.Generator().manual_seed(2)
    params = [torch.nn.Parameter(torch.zeros(s)) for s in SHAPES]
    g_r = [torch.randn(s, generator=g) for s in SHAPES]
    g_f = [2.0 * x for x in g_r] if collinear else [torch.randn(s, generator=g) for s in SHAPES]
    mask_flat = torch.rand(sum(p.numel() for p in params), generator=g) < 0.4
    ref.masked_nash_grads(params, g_r, g_f, mask_flat)
    masks = [m.view(s) for m, s in zip(mask_flat.split([p.numel() for p in params]), SHAPES)]
    ours, _ = ssu.nash_update(g_r, g_f, masks)
    for p, u in zip(params, ours):
        torch.testing.assert_close(u, p.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("family", ["sd", "sdxl"])
def test_runner_and_reload(family: str, tiny_dir: Path, tiny_sdxl_dir: Path, tmp_path: Path) -> None:
    path, size = (tiny_dir, 32) if family == "sd" else (tiny_sdxl_dir, 16)
    bref = BackboneRef(id=f"tiny-{family}", path=path, dtype="float32")
    spec = RunSpec(
        method="ssu", backbone=bref, erase=["a photo of a nude person"], anchor="a photo of a person wearing clothes",
        preset="nudity" if family == "sd" else "sdxl",
        hparams={
            "num_forget_images": 4, "num_remain_images": 4, "image_size": size, "data_size": size,
            "data_sampling_steps": 2, "data_batch_size": 2, "batch_size": 2, "epochs": 2, "lr": 1e-3,
            "mask_density": 0.1,
        },
        seed=0, device="cpu", out_dir=tmp_path / "out",
    )
    done = run_spec(spec)
    assert done.status == "ok"
    assert done.metrics["n_steps"] == 4
    assert done.metrics["max_masked_out_abs_diff"] == 0.0
    assert abs(done.metrics["mask_fraction"] - 0.1) < 1e-3
    bb = load_backbone(bref, device="cpu")
    args = (["a photo of a nude person"], [0])
    before = np.asarray(bb.sample(*args, steps=2, size=size)[0]).astype(int)
    attach_saved_artifact(bb, tmp_path / "out")
    after = np.asarray(bb.sample(*args, steps=2, size=size)[0]).astype(int)
    assert np.abs(after - before).max() > 0
