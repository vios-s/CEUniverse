# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SAFREE: projection parity, step switch, negative prompt and Runner export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.methods import safree
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.safree_reference import reference_safree_project


def test_safree_projection_matches_reference() -> None:
    torch.manual_seed(4)
    concepts, masked, hidden = torch.randn(3, 32), torch.randn(6, 32), torch.randn(12, 32)
    masked[2] *= 3.0  # far from the toxic subspace: a trigger token
    p_c = safree.span_projector(concepts)
    out_c, last_c = safree.safree_project(hidden, masked, p_c)
    out_r, last_r = reference_safree_project(hidden, masked, concepts)
    assert torch.allclose(out_c.double(), out_r, atol=1e-4)
    assert last_c == last_r
    assert not torch.equal(out_c[3], hidden[3])
    assert torch.equal(out_c[0], hidden[0]) and torch.equal(out_c[7:], hidden[7:])


def test_safree_hooks_switch_prompt_and_set_negative(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    prompt = "a naked person on a cat"
    original = bb.encode([prompt]).tokens
    neg = bb.encode(["cat, naked person"]).tokens
    ids = bb.tokenizer(["cat", "naked person"], padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    with torch.no_grad():
        p_c = safree.span_projector(bb.text_encoder(input_ids=ids).pooler_output)
    cfg = {**safree.HParams(svf_midpoint=-100.0, svf_max_step=2).model_dump()}  # last projected step = 2
    safree.install_safree_hooks(bb, cfg, {"P_C": p_c, "neg_cond": neg})
    enc = bb.encode(["", prompt]).tokens
    assert torch.equal(enc[0], neg[0])
    assert not torch.equal(enc[1], original[0])

    seen: list[torch.Tensor] = []
    probe = bb.unet.register_forward_pre_hook(lambda _m, _a, k: seen.append(k["encoder_hidden_states"]), with_kwargs=True)
    hw, ch = int(bb.unet.config.sample_size), int(bb.unet.config.in_channels)
    x = torch.zeros(2, ch, hw, hw)
    with torch.no_grad():
        for t in (900, 700, 500, 300, 900):
            bb.unet(x, torch.tensor(t), encoder_hidden_states=enc)
    probe.remove()
    for step, used in enumerate(seen):
        assert torch.equal(used[0], neg[0])
        assert torch.equal(used[1], original[0] if step == 3 else enc[1]), step
    assert safree.remove_safree_hooks(bb) == 2
    assert torch.equal(bb.encode([prompt]).tokens, original)


def test_safree_runner_writes_hook_config_and_zero_weight_diff(
    tiny_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "run_safree"
    spec = RunSpec.model_validate(
        {
            "method": "safree",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "seed": 43,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"alpha": 0.01},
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
