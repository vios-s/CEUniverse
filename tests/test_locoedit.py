# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for LocoEdit: closed-form ridge parity and localized frozen-window invariance."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import locoedit
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.locoedit_reference import reference_locoedit_update


def test_locoedit_closed_form_parity(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    layers = locoedit.find_locoedit_layers(bb.unet, start_loc=1, seq=2)
    assert len(layers) == 2

    kp = locoedit.build_locoedit_prompts(["cat"], "object")
    k64 = locoedit.extract_subject_token_embeddings(bb, kp)
    v64 = locoedit.extract_subject_token_embeddings(bb, ["a photo"] * len(kp))

    w = dict(bb.unet.named_modules())[layers[0]].weight
    w_ceu = locoedit.locoedit_solve_weight(w, k64, v64, reg_key=1.0)
    w_ref = reference_locoedit_update(w, k64, v64, reg_key=1.0)
    assert torch.allclose(w_ceu, w_ref, atol=1e-9, rtol=1e-9)


def test_locoedit_runner_local_window_only(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_locoedit"
    spec = RunSpec.model_validate(
        {
            "method": "locoedit",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "a photo",
            "seed": 5,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"concept_type": "object", "start_loc": 1, "seq": 2, "reg_key": 0.5},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_edited_tensors"] == 2
    assert done.metrics["n_changed"] == 2
