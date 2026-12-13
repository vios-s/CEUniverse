# MIT License — Copyright (c) 2026 CEUniverse authors
"""Unit tests for Wave-2 shared operators: PEFT LoRA, LowRankLinearWrapper, differentiable attention, and runner artifacts."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
from pydantic import BaseModel
from safetensors.torch import load_file

from ceu.ops.attention import capture_differentiable_attention
from ceu.ops.lora import (
    attach_peft_lora,
    extract_peft_lora_artifacts,
    install_kv_lora_wrappers,
    merge_and_unload_peft_lora,
    remove_kv_lora_wrappers,
)
from ceu.ops.params import snapshot_parameters_cpu
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec


def test_differentiable_attention_preserves_gradients(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    cond = bb.encode(["a tiny test prompt"], grad=False)
    x_t = torch.randn(1, 4, 8, 8)
    t = torch.tensor([500], dtype=torch.long)

    with capture_differentiable_attention(bb.unet, cross_only=True) as attn_maps:
        _ = bb.predict(x_t, t, cond)
        assert len(attn_maps) > 0
        first_map = next(iter(attn_maps.values()))
        assert first_map.requires_grad
        loss = (first_map ** 2).sum()

    loss.backward()
    has_kv_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in bb.parameters("text_kv").values()
    )
    assert has_kv_grad


def test_peft_lora_attach_extract_merge(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    base_cpu = {k: p.detach().cpu().clone() for k, p in bb.unet.named_parameters()}
    peft_unet = attach_peft_lora(
        bb.unet,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        rank=2,
        lora_alpha=2,
        init_lora_weights="gaussian",
    )
    cond = bb.encode(["test prompt"], grad=False)
    out = peft_unet(torch.randn(1, 4, 8, 8), torch.tensor([100]), encoder_hidden_states=cond.tokens).sample
    loss = (out ** 2).mean()
    loss.backward()

    trainable_params = [p for p in peft_unet.parameters() if p.requires_grad]
    assert len(trainable_params) > 0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in trainable_params)

    # Nudge lora_B slightly so merge changes weights deterministically
    with torch.no_grad():
        for name, p in peft_unet.named_parameters():
            if "lora_B" in name:
                p.add_(0.05)

    sd, cfg = extract_peft_lora_artifacts(peft_unet)
    assert len(sd) > 0
    assert cfg["r"] == 2
    json.dumps(cfg)

    merged, edited_keys = merge_and_unload_peft_lora(peft_unet, base_cpu)
    assert len(edited_keys) > 0
    assert all(k.startswith("unet.") for k in edited_keys)
    bb.unet = merged


def test_kv_lora_wrappers_install_train_and_remove(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    wrappers = install_kv_lora_wrappers(bb.unet, rank=1, alpha=None, include_to_k=True, include_to_v=True)
    assert len(wrappers) == len(bb.edit_targets("text_kv"))

    cond = bb.encode(["erase target"], grad=False)
    with capture_differentiable_attention(bb.unet, cross_only=True) as attn_maps:
        _ = bb.predict(torch.randn(1, 4, 8, 8), torch.tensor([250]), cond)
        loss = sum((m ** 2).mean() for m in attn_maps.values())
    loss.backward()

    assert any(
        w.up.weight.grad is not None and w.up.weight.grad.abs().sum().item() > 0
        for w in wrappers.values()
    )

    orig_first_w = next(iter(wrappers.values())).base.weight.detach().clone()
    with torch.no_grad():
        next(iter(wrappers.values())).up.weight.fill_(0.01)
    remove_kv_lora_wrappers(bb.unet, wrappers, merge=False)
    for mod in bb.edit_targets("text_kv").values():
        assert isinstance(mod, torch.nn.Linear)
    assert torch.equal(next(iter(bb.edit_targets("text_kv").values())).weight, orig_first_w)


def test_runner_lora_and_hook_config_artifacts(tiny_dir: Path, tmp_path: Path) -> None:
    class DummyHP(BaseModel):
        pass

    def lora_run(bb, spec, hp, log: logging.Logger):
        before = snapshot_parameters_cpu(bb)
        edited_k = sorted(before.keys())[0]
        with torch.no_grad():
            bb.parameters("all")[edited_k].add_(0.1)
        return {
            "edited": [edited_k],
            "lora_state_dict": {"fake.lora_A.weight": torch.ones(2, 4)},
            "lora_config": {"r": 2, "target_modules": ["to_q"]},
        }

    lora_mod = SimpleNamespace(
        CAPS={"multi_erase": True, "preserve": True, "anchor": True},
        HParams=DummyHP,
        run=lora_run,
    )
    out_lora = tmp_path / "lora_out"
    spec_lora = RunSpec.model_validate(
        {
            "method": "dummy_lora",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["nudity"],
            "seed": 1,
            "device": "cpu",
            "out_dir": str(out_lora),
        }
    )
    done_lora = run_spec(spec_lora, method_module=lora_mod)
    assert (out_lora / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_lora / "lora_adapter" / "adapter_config.json").is_file()
    assert (out_lora / "edited.safetensors").is_file()
    assert "lora_adapter/adapter_model.safetensors" in done_lora.output_files

    def hook_run(bb, spec, hp, log: logging.Logger):
        return {
            "edited": [],
            "hook_config": {"mode": "safree", "alpha": 0.01},
            "hook_tensors": {"proj": torch.zeros(4, 4)},
        }

    hook_mod = SimpleNamespace(
        CAPS={"multi_erase": True, "preserve": True, "anchor": True},
        HParams=DummyHP,
        run=hook_run,
    )
    out_hook = tmp_path / "hook_out"
    spec_hook = RunSpec.model_validate(
        {
            "method": "dummy_hook",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["nudity"],
            "seed": 1,
            "device": "cpu",
            "out_dir": str(out_hook),
        }
    )
    done_hook = run_spec(spec_hook, method_module=hook_mod)
    assert (out_hook / "hook_config.json").is_file()
    assert (out_hook / "hook_tensors.safetensors").is_file()
    assert not (out_hook / "edited.safetensors").exists()
    loaded = Done.model_validate_json((out_hook / "DONE.json").read_text())
    assert loaded.status == "ok"
    assert "hook_config.json" in done_hook.output_files
    assert load_file(str(out_hook / "hook_tensors.safetensors"))["proj"].shape == (4, 4)
