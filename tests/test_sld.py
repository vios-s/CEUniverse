# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SLD: multi-step guidance parity, hook sampling effect, removal, and Runner export."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from ceu.methods import sld
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.sld_reference import reference_sld_guidance


def test_sld_step_parity_with_reference() -> None:
    torch.manual_seed(0)
    mom_c = None
    mom_r = None
    guidance_scale = 7.5
    for step_idx in range(15):
        eu = torch.randn(2, 4, 8, 8)
        et = torch.randn(2, 4, 8, 8)
        es = torch.randn(2, 4, 8, 8)

        adj_text, mom_c, _ = sld.compute_sld_step(
            eu,
            et,
            es,
            mom_c,
            step_idx=step_idx,
            sld_guidance_scale=1000.0,
            sld_warmup_steps=5,
            sld_threshold=0.01,
            sld_momentum_scale=0.3,
            sld_mom_beta=0.4,
        )
        cfg_ceu = eu + guidance_scale * (adj_text - eu)
        cfg_ref, mom_r = reference_sld_guidance(
            eu,
            et,
            es,
            mom_r,
            step_idx=step_idx,
            guidance_scale=guidance_scale,
            sld_guidance_scale=1000.0,
            sld_warmup_steps=5,
            sld_threshold=0.01,
            sld_momentum_scale=0.3,
            sld_mom_beta=0.4,
        )
        assert torch.allclose(cfg_ceu, cfg_ref, atol=1e-6)
        assert torch.allclose(mom_c, mom_r, atol=1e-6)


def test_sld_hook_and_runner(
    fresh_tiny_bb,
    tiny_dir: Path,
    tmp_path: Path,
) -> None:
    bb = fresh_tiny_bb
    base_img = np.asarray(bb.sample(["cat"], [123], steps=4, guidance_scale=7.5, size=64)[0])

    hp = sld.HParams(preset="custom", sld_guidance_scale=1000.0, sld_warmup_steps=0, sld_threshold=1.0)
    spec_mem = RunSpec.model_validate(
        {
            "method": "sld",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 11,
            "device": "cpu",
            "out_dir": str(tmp_path / "mem"),
        }
    )
    res = sld.run(bb, spec_mem, hp, logging.getLogger("test_sld"))
    assert res["metrics"]["max_frozen_abs_diff"] == 0.0

    hooked_img = np.asarray(bb.sample(["cat"], [123], steps=4, guidance_scale=7.5, size=64)[0])
    assert not np.array_equal(base_img, hooked_img)

    assert sld.remove_sld_hooks(bb) == 1
    restored_img = np.asarray(bb.sample(["cat"], [123], steps=4, guidance_scale=7.5, size=64)[0])
    assert np.array_equal(base_img, restored_img)

    out_dir = tmp_path / "run_sld"
    spec = RunSpec.model_validate(
        {
            "method": "sld",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 11,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"preset": "medium"},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "hook_config.json").is_file()
    assert (out_dir / "hook_tensors.safetensors").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
