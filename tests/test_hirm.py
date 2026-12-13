# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for HiRM: parameter selection, steering loss & grad parity, and Runner text_encoder delta."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import hirm
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.hirm_reference import reference_hirm_step


def test_hirm_hook_loss_and_gradient_parity(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)

    sel_keys, _ = hirm.select_hirm_text_encoder_params(bb_c, "first-attn")
    assert all(k.startswith("text_encoder.") for k in sel_keys)
    assert any(".layers.0.self_attn." in k or ".layers.0.mlp.fc" in k for k in sel_keys)
    assert not any(".layers.1." in k for k in sel_keys)

    hirm.select_hirm_text_encoder_params(bb_r, "first-attn")

    ids = bb_c.tokenizer(
        ["cat"], padding="max_length", max_length=bb_c.tokenizer.model_max_length, return_tensors="pt"
    ).input_ids
    tm_c = getattr(bb_c.text_encoder, "text_model", bb_c.text_encoder)
    tm_r = getattr(bb_r.text_encoder, "text_model", bb_r.text_encoder)
    hidden = int(tm_c.config.hidden_size)
    vec = hirm.build_hirm_steering_vector(
        ids.shape[1], hidden, 50.0, generator=torch.Generator().manual_seed(3)
    )
    assert abs(float(vec.norm().item()) - 50.0) < 1e-4

    # CEUniverse forward + hook
    cap: list[torch.Tensor] = []
    h = tm_c.encoder.layers[-1].self_attn.out_proj.register_forward_hook(
        lambda _m, _i, o: cap.append(o[0] if isinstance(o, tuple) else o)
    )
    try:
        _ = bb_c.text_encoder(input_ids=ids)
        loss_c = hirm.compute_hirm_loss(cap[-1].float(), vec)
    finally:
        h.remove()
    loss_c.backward()

    loss_r = reference_hirm_step(
        bb_r.text_encoder,
        ids,
        tm_r.encoder.layers[-1].self_attn.out_proj,
        vec,
    )
    loss_r.backward()

    assert abs(loss_c.item() - loss_r.item()) < 1e-6
    for (nc, pc), (nr, pr) in zip(
        bb_c.text_encoder.named_parameters(), bb_r.text_encoder.named_parameters()
    ):
        assert nc == nr
        if pc.requires_grad:
            assert pc.grad is not None and pr.grad is not None
            assert torch.allclose(pc.grad, pr.grad, atol=1e-6)
        else:
            assert pc.grad is None


def test_hirm_runner_writes_text_encoder_delta_and_preserves_unet(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_hirm"
    spec = RunSpec.model_validate(
        {
            "method": "hirm",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 42,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "tune_mode": "first-attn",
                "steering_coeff": 50.0,
                "epochs": 4,
                "lr": 1e-2,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_changed"] > 0
    assert done.metrics["loss_final"] < done.metrics["loss_initial"]
