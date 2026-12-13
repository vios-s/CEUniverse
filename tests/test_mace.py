# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for MACE (NTU Non-Commercial in methods_nc): Stage-1 CFR parity, Stage-2/3 multi-concept, frozen invariant."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods_nc import mace
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.mace_reference import reference_mace_cfr_layer


def test_mace_stage1_cfr_parity_vs_reference(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    proj = mace.mace_projection_layers(bb, with_to_k=True)
    w0 = [m.weight.detach().clone() for m in proj]

    pairs = [("nudity", "person"), ("van gogh", "a painting")]
    ctxs, vals = mace.prepare_cfr_pairs(bb, proj, w0, pairs, all_words=False)

    # Create synthetic prior cache matching layer count and shapes
    prior_cache: dict[str, torch.Tensor] = {}
    for i, w in enumerate(w0):
        c_rand = torch.randn(10, w.shape[1])
        v_rand = c_rand @ w.T
        prior_cache[f"{i}_for_mat1"] = v_rand.T @ c_rand
        prior_cache[f"{i}_for_mat2"] = c_rand.T @ c_rand

    mace.mace_cfr_solve(
        proj,
        w0,
        contexts_list=[ctxs],
        valuess_list=[vals],
        lamb=0.5,
        preserve_scale=1.0,
        prior_cache=prior_cache,
    )

    for i, (layer, orig_w) in enumerate(zip(proj, w0)):
        ref_w = reference_mace_cfr_layer(
            orig_w,
            ctxs,
            [v[i] for v in vals],
            lamb=0.5,
            preserve_scale=1.0,
            mat1_cache=prior_cache[f"{i}_for_mat1"],
            mat2_cache=prior_cache[f"{i}_for_mat2"],
            dtype=torch.float64,
        )
        assert torch.allclose(layer.weight.detach(), ref_w, atol=1e-5, rtol=1e-5)


def test_mace_multi_concept_three_stage_runner_and_frozen_invariant(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "mace_3stage"
    spec = RunSpec.model_validate(
        {
            "method": "mace",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["nudity", "church"],
            "anchor": ["person", "building"],
            "preserve": ["a photo of a cat"],
            "hparams": {
                "lamb": 0.5,
                "num_aug_prompts": 2,
                "lora_rank": 1,
                "lora_steps": 3,
                "lr": 1e-2,
                "importance_sampling": False,
                "fuse_preserve_scale": 1e-2,
            },
            "seed": 3,
            "device": "cpu",
            "out_dir": str(out),
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out / "DONE.json").read_text())
    assert loaded.status == "ok"
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_concepts"] == 2
    assert done.metrics["stage2_steps_total"] == 6
    assert done.metrics["n_changed"] > 0
    assert done.metrics["stage2_loss_initial"] > 0.0
