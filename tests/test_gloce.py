# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for GLoCE: gated output projection parity and Runner artifact export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import gloce
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.gloce_reference import reference_gloce_forward


def test_gloce_layer_forward_parity() -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(12, 16, bias=False)
    layer = gloce.GLoCELayerOutProp("test", lin, gate_rank=2, update_rank=3, degen_rank=3, eta=1.0)
    with torch.no_grad():
        layer.lora_update.normal_(std=0.2)
        layer.lora_degen.normal_(std=0.2)
        layer.bias.normal_(std=0.1)
        layer.debias.normal_(std=0.1)
    layer.enabled = True

    x = torch.randn(2, 5, 12)
    out_c = layer(x)
    out_r = reference_gloce_forward(
        lin,
        x,
        layer.selector.select_weight,
        layer.selector.select_mean_diff,
        layer.selector.imp_center,
        layer.selector.imp_slope,
        layer.lora_update,
        layer.lora_degen,
        layer.bias,
        layer.debias,
        eta=1.0,
    )
    assert torch.allclose(out_c, out_r, atol=1e-6)


def test_gloce_runner_exports_lora_adapter_and_keeps_base_frozen(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_gloce"
    spec = RunSpec.model_validate(
        {
            "method": "gloce",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "preserve": ["dog", "tree", "house"],
            "seed": 33,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "scope": "unet_ca_v",
                "gate_rank": 1,
                "update_rank": 2,
                "degen_rank": 2,
                "rollout_steps": 3,
                "start_timestep": 0,
                "end_timestep": 2,
                "max_anchors": 3,
            },
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "lora_adapter" / "adapter_config.json").is_file()
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0
    assert done.metrics["n_gloce_layers"] > 0
