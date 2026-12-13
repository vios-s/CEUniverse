# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for AdaVD: spread embedding, Gram-Schmidt & projection parity, and Runner hook_config."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import adavd
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.adavd_reference import reference_single_ortho_decomp


def test_adavd_orthogonal_decomposition_and_gram_schmidt() -> None:
    torch.manual_seed(0)
    target = torch.randn(4, 10, 8)
    probe = torch.randn(4, 10, 8)

    era_ceu = adavd.compute_orthogonal_complement(
        target.unsqueeze(0), probe, sigmoid_setting=(100.0, 0.93, 2.0)
    )
    era_ref = reference_single_ortho_decomp(target, probe, sigmoid_setting=(100.0, 0.93, 2.0))
    assert torch.allclose(era_ceu, era_ref, atol=1e-6)
    # BOS token position 0 must remain strictly zeroed
    assert torch.allclose(era_ceu[:, 0, :], torch.zeros_like(era_ceu[:, 0, :]))

    # Multi-concept Gram-Schmidt basis should be orthogonal across concepts
    vecs = torch.randn(2, 32)
    proj_m, basis = adavd.gram_schmidt_matrix(vecs)
    assert torch.allclose(basis, proj_m @ vecs, atol=1e-5)
    assert abs(float(torch.dot(basis[0], basis[1]).item())) < 1e-4

    era_multi = adavd.compute_orthogonal_complement(
        torch.stack([target, target * 0.5 + 0.1], dim=0),
        probe,
        sigmoid_setting=None,
        project_matrix=torch.eye(2).unsqueeze(0).repeat(10, 1, 1),
        ortho_basis=torch.randn(10, 2, 32),
    )
    assert era_multi.shape == probe.shape and torch.isfinite(era_multi).all()


def test_adavd_runner_writes_hook_config_and_zero_weight_diff(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_adavd"
    spec = RunSpec.model_validate(
        {
            "method": "adavd",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat", "dog"],
            "seed": 31,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "atten_type": "retain",
                "record_type": "values",
                "total_timesteps": 4,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "hook_config.json").is_file()
    assert (out_dir / "hook_tensors.safetensors").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_hook_layers"] > 0
