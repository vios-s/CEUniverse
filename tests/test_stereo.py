# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for STEREO: APG & compositional guidance parity and 2-stage STE+REO Runner."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import stereo
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.stereo_reference import ref_compositional_guidance, ref_normalized_guidance


def test_stereo_apg_and_compositional_guidance_parity() -> None:
    torch.manual_seed(0)
    pu = torch.randn(1, 4, 8, 8)
    pc1 = torch.randn(1, 4, 8, 8)
    pc2 = torch.randn(1, 4, 8, 8)

    g_ceu = stereo.normalized_guidance(pc1, pu, guidance_scale=1.0, eta=1.0)
    g_ref = ref_normalized_guidance(pc1, pu, guidance_scale=1.0, eta=1.0)
    assert torch.allclose(g_ceu, g_ref, atol=1e-6)

    c_ceu = stereo.normalized_compositional_guidance([pc1, pc2], pu, [-2.0, 2.0], eta=1.0)
    c_ref = ref_compositional_guidance([pc1, pc2], pu, [-2.0, 2.0], eta=1.0)
    assert torch.allclose(c_ceu, c_ref, atol=1e-6)


def test_stereo_runner_ste_and_reo_stages(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_stereo"
    spec = RunSpec.model_validate(
        {
            "method": "stereo",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "preserve": ["dog", "tree"],
            "seed": 29,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "selector": "noxattn",
                "n_ste_iters": 1,
                "ste_steps": 2,
                "ci_steps": 2,
                "reo_steps": 2,
                "ddim_steps": 4,
                "initializer_prompt": "x",  # one token in the tiny vocabulary
                "num_gallery_images": 2,
                "gallery_sampling_steps": 2,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_discovered_adv"] == 1
    assert done.metrics["ste_loss_mean"] > 0  # zero when stage 1 erases nothing
    assert done.metrics["n_changed"] > 0
