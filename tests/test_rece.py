# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for RECE iterative closed-form editing and registry integration."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.methods import rece, uce
from ceu.registry import load_registry
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.rece_reference import rece_reference_edit


def _make_rece_spec(tiny_dir: Path, out_dir: Path, **overrides) -> RunSpec:
    data = {
        "method": "rece",
        "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
        "erase": ["nudity", "nsfw"],
        "anchor": "",
        "preserve": [],
        "hparams": {},
        "seed": 0,
        "device": "cpu",
        "out_dir": str(out_dir),
    }
    data.update(overrides)
    return RunSpec.model_validate(data)


def test_rece_matches_reference_float64_and_float32(tiny_dir: Path) -> None:
    bb_ours_f64 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_ref = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    spec = _make_rece_spec(tiny_dir, tiny_dir.parent / "unused_rece")
    hp = rece.HParams(epochs=2, regular_scale=0.1, lamb=0.1, erase_scale=1.0, preserve_scale=0.1)

    # Run our UCE+RECE with float64 kept inside RECE epochs
    _, ours_f64 = rece._run_rece_epochs(
        bb_ours_f64, spec, hp, logging.getLogger("test.rece.f64"), keep_float64=True
    )

    # Snapshot base W0, apply identical UCE init, then run literal float64 reference oracle
    ca_ref = bb_ref.cross_attn_layers()
    mats_ref = [l.to_v for l in ca_ref] + [l.to_k for l in ca_ref]
    w0_base = [m.weight.detach().clone().to(torch.float64) for m in mats_ref]
    uce.run(bb_ref, spec, uce.HParams(), logging.getLogger("test.rece.ref_uce"))
    oracle_f64 = rece_reference_edit(
        bb_ref,
        w0_base,
        erase=spec.erase,
        anchors=[" "] * len(spec.erase),
        retain_texts=[" "] * len(spec.erase),
        epochs=2,
        regular_scale=0.1,
        lamb=0.1,
        erase_scale=1.0,
        preserve_scale=0.1,
        dtype=torch.float64,
    )

    max_f64_diff = max(
        float((ours_f64[k] - oracle_f64[k]).abs().max().item()) for k in oracle_f64
    )
    assert max_f64_diff <= 1e-9, max_f64_diff

    # End-to-end float32 rece.run vs float64 oracle <= 1e-6 relative error
    bb_ours_f32 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    orig_sd = {k: v.detach().clone() for k, v in bb_ours_f32.unet.state_dict().items()}
    res = rece.run(bb_ours_f32, spec, hp, logging.getLogger("test.rece.f32"))
    edited_sd = bb_ours_f32.unet.state_dict()
    for key, oracle_w in oracle_f64.items():
        unet_k = key.removeprefix("unet.")
        rel = float(
            (edited_sd[unet_k].to(torch.float64) - oracle_w).norm().item()
            / max(oracle_w.norm().item(), 1e-12)
        )
        assert rel <= 1e-6, (key, rel)

    changed = [k for k in orig_sd if not torch.equal(orig_sd[k], edited_sd[k])]
    assert changed and all("attn2.to_k" in k or "attn2.to_v" in k for k in changed)
    assert len(res["edited"]) == 2 * len(bb_ours_f32.cross_attn_layers())
    assert len(res["metrics"]["epoch_edit_rel_norm_mean"]) == 2


def test_rece_zero_epochs_matches_uce_and_validation(tiny_dir: Path) -> None:
    bb_uce = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_r0 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    spec = _make_rece_spec(tiny_dir, tiny_dir.parent / "r0")
    uce.run(bb_uce, spec, uce.HParams(), logging.getLogger("test.uce0"))
    rece.run(bb_r0, spec, rece.HParams(epochs=0), logging.getLogger("test.rece0"))

    for k, v in bb_uce.unet.state_dict().items():
        assert torch.equal(v, bb_r0.unet.state_dict()[k]), k

    with pytest.raises(ValueError, match="only supports technique='replace'"):
        rece.run(
            bb_r0, spec, rece.HParams(technique="tensor"), logging.getLogger("test.rece.bad")
        )


def test_rece_runner_and_registry_end_to_end(tiny_dir: Path, tmp_path: Path) -> None:
    reg_dir = Path(__file__).resolve().parents[1] / "methods"
    reg = load_registry(reg_dir)
    assert "rece" in reg
    assert reg["rece"].accepts == rece.CAPS

    out = tmp_path / "rece_e2e"
    spec = _make_rece_spec(tiny_dir, out, preset="nudity")
    done = run_spec(spec)
    assert done.status == "ok"
    loaded_done = Done.model_validate_json((out / "DONE.json").read_text())
    assert loaded_done.metrics["n_epochs"] == 3
    assert loaded_done.metrics["n_tensors"] == 2 * len(
        load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu").cross_attn_layers()
    )
