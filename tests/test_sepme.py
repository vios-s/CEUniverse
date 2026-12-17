# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SepME: float64 nullspace orthogonality, loss parity, and multi-concept Runner delta."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import sepme
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.sepme_reference import reference_nullspace_svd, reference_sepme_loss


def test_sepme_nullspace_and_loss_parity() -> None:
    torch.manual_seed(21)
    # Construct rank-deficient retain matrix so exact nullspace exists
    retain = torch.randn(6, 16, dtype=torch.float64)
    b_c = sepme.compute_nullspace_basis(retain, svd_tol=1e-4)
    b_r = reference_nullspace_svd(retain, svd_tol=1e-4)
    assert b_c.shape == b_r.shape == (10, 16)
    assert float((b_c @ retain.T).abs().max().item()) < 1e-12

    p = torch.randn(12, b_c.shape[0], dtype=torch.float64)
    delta_w = p @ b_c
    assert float((delta_w @ retain.T).abs().max().item()) < 1e-11

    sc = torch.randn(2, 4, 8, 8)
    su = torch.randn(2, 4, 8, 8)
    tc = torch.randn(2, 4, 8, 8)
    tu = torch.randn(2, 4, 8, 8)
    l_c = sepme.compute_sepme_loss(sc, su, tc, tu, [delta_w.float()], reg_beta=1e-3)
    l_r = reference_sepme_loss(sc, su, tc, tu, [delta_w.float()], reg_beta=1e-3)
    assert torch.allclose(l_c, l_r, atol=1e-6)


def test_sepme_runner_and_orthogonality_roundtrip(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_sepme"
    spec = RunSpec.model_validate(
        {
            "method": "sepme",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat", "hat"],
            "anchor": "dog",
            "preserve": ["a scenic mountain"],
            "seed": 33,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"iterations": 3, "lr": 1e2, "num_images": 2, "sampling_steps": 2, "stop_threshold": -1e9},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_rel_edit"] > 0.0

    # Verify strict delta load shifts weights cleanly on attn2.{to_k,to_v}
    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    before = {k: p.clone() for k, p in base_bb.parameters("text_kv").items()}
    base_bb.load_delta(out_dir, strict_base=True)
    after = base_bb.parameters("text_kv")
    assert any(not torch.allclose(before[k], after[k], atol=1e-7) for k in before)


def test_sepme_null_space_keeps_the_padding_tokens(tiny_dir: Path) -> None:
    bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    rows = sepme._extract_unique_retain_tokens(bb, ["", "a dog"])
    assert rows.shape[0] == 2 * bb.tokenizer.model_max_length
