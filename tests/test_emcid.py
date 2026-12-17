# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for EMCID: float64 normal-equation parity and end-to-end Runner delta check."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import emcid
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.emcid_reference import reference_emcid_solve


def test_emcid_normal_equation_parity() -> None:
    torch.manual_seed(5)
    d_ff, d_hid, m = 24, 16, 4
    pres = torch.randn(10, d_ff, dtype=torch.float64)
    cov = (pres.T @ pres) / pres.shape[0]
    keys = torch.randn(d_ff, m, dtype=torch.float64)
    resid = torch.randn(d_hid, m, dtype=torch.float64)

    upd_c = emcid.solve_emcid_normal_equations(cov, keys, resid, mom2_weight=50.0, ridge=1e-5)
    upd_r = reference_emcid_solve(cov, keys, resid, mom2_weight=50.0, ridge=1e-5)
    assert torch.allclose(upd_c, upd_r, atol=1e-10)


def test_emcid_runner_and_delta_roundtrip(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_emcid"
    spec = RunSpec.model_validate(
        {
            "method": "emcid",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat", "hat"],
            "anchor": "dog",
            "preserve": ["a scenic mountain"],
            "seed": 42,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "edit_layers": [0, 1],
                "v_num_grad_steps": 3,
                "sample_steps": 2,
                "mom2_weight": 10.0,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert len(done.metrics["active_layers"]) >= 1
    assert done.metrics["max_rel_edit"] > 0.0

    # Verify strict delta loading onto fresh tiny backbone shifts erased prompt representation
    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    before = base_bb.encode(["cat"], grad=False).tokens.clone()
    base_bb.load_delta(out_dir, strict_base=True)
    after = base_bb.encode(["cat"], grad=False).tokens.clone()
    assert not torch.allclose(before, after, atol=1e-6)
