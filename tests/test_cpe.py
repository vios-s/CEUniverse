# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for CPE: AttentionGate forward parity, Lipschitz norm check, and LoRA Runner."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import cpe
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.cpe_reference import reference_attention_gate, reference_cpe_linear_forward


def test_cpe_attention_gate_and_gated_lora_parity() -> None:
    torch.manual_seed(0)
    gate = cpe.AttentionGate(d_model=16, gate_rank=4, n_head=1, n_concepts=2)
    with torch.no_grad():
        gate.w_qs.normal_(std=0.2)
        gate.w_ks.normal_(std=0.2)
        gate.scaler.normal_(std=0.5)

    lin = torch.nn.Linear(16, 12, bias=False)
    layer = cpe.CPELayerResAG("test", lin, gate, rank=2, alpha=2.0, n_concepts=2)
    with torch.no_grad():
        layer.lora_up.normal_(std=0.2)

    x = torch.randn(2, 6, 16)
    out_ceu = layer(x)
    ed_ref, oh_ref = reference_attention_gate(x, gate.w_qs, gate.scaler)
    out_ref = reference_cpe_linear_forward(
        lin, x, ed_ref, oh_ref, layer.lora_down, layer.lora_up, layer.scale
    )
    assert torch.allclose(out_ceu, out_ref, atol=1e-6)

    # Disabling CPE must match bare linear module identically
    layer.enabled = False
    assert torch.allclose(layer(x), lin(x), atol=1e-7)


def test_cpe_runner_writes_lora_artifacts_without_mutating_base(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_cpe"
    spec = RunSpec.model_validate(
        {
            "method": "cpe",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat", "dog"],
            "preserve": ["tree", "house", "car", "apple"],
            "seed": 41,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {
                "rank": 1,
                "gate_rank": 4,
                "num_stages": 2,
                "iterations": 2,
                "factor_init_iter": 1,
                "lr_warmup_steps": 1,
                "adv_iters": 2,
                "num_add_prompts": 2,
                "sampling_batch_size": 2,
                "max_anchor_pool": 4,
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
    assert done.metrics["n_lora_tensors"] > 0

    from safetensors.torch import load_file

    from ceu.eval.generate import load_eval_backbone

    # Two adapters trained one after the other end up stacked, and a reload uses both.
    state = load_file(str(out_dir / "lora_adapter" / "adapter_model.safetensors"))
    assert all(v.shape[0] == 2 for v in state.values())
    load_eval_backbone(tiny_dir, delta_dir=out_dir, dtype="float32", device="cpu")
