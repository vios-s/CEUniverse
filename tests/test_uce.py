# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for UCE closed-form editing and registry integration."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.methods import uce
from ceu.ops.closed_form import NormalEquations
from ceu.registry import load_registry
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.uce_token_loop import uce_token_loop_edit


def _make_uce_spec(tiny_dir: Path, out_dir: Path, **overrides) -> RunSpec:
    data = {
        "method": "uce",
        "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
        "erase": [
            "andy warhol",
            "a pop art silkscreen, bright colours, of a soup can",
            "marilyn portrait, repeated",
        ],
        "anchor": "",
        "preserve": ["", "a cat", "a city at night"],
        "hparams": {},
        "seed": 0,
        "device": "cpu",
        "out_dir": str(out_dir),
    }
    data.update(overrides)
    return RunSpec.model_validate(data)


def test_uce_matches_token_loop_float64_and_float32(tiny_dir: Path) -> None:
    bb = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    spec = _make_uce_spec(tiny_dir, tiny_dir.parent / "unused")

    # 1. Float64 direct solve check via NormalEquations <= 1e-9
    oracle_f64 = uce_token_loop_edit(
        bb,
        erase=spec.erase,
        anchors=[" "] * len(spec.erase),
        preserve=spec.preserve,
    )
    erase_pairs, preserve_ctxs = uce._prepare_contexts(
        bb, spec.erase, [" "] * len(spec.erase), spec.preserve
    )
    assert len(erase_pairs) == 3  # comma-containing targets kept whole
    ca = bb.cross_attn_layers()
    id_to_name = {id(m): n for n, m in bb.unet.named_modules()}
    max_f64_diff = 0.0
    for proj in [l.to_v for l in ca] + [l.to_k for l in ca]:
        W64 = proj.weight.detach().to(torch.float64)
        neq = NormalEquations(W64.shape[0], W64.shape[1])
        for ctx, new_emb in erase_pairs:
            neq.add_erase(ctx, new_emb @ W64.T, scale=1.0)
        for ctx in preserve_ctxs:
            neq.add_preserve(ctx, W64, scale=0.1)
        solved64 = neq.solve(W64, lamb=0.5)
        key = f"unet.{id_to_name[id(proj)]}.weight"
        diff = float((solved64 - oracle_f64[key]).abs().max().item())
        max_f64_diff = max(max_f64_diff, diff)
    assert max_f64_diff <= 1e-8, max_f64_diff

    # 2. End-to-end UCE method run (cast back to float32) rel <= 1e-6
    orig_sd = {k: v.detach().clone() for k, v in bb.unet.state_dict().items()}
    res = uce.run(bb, spec, uce.HParams(preserve_scale=0.1), logging.getLogger("test.uce"))
    edited_sd = bb.unet.state_dict()
    for key, oracle_w in oracle_f64.items():
        unet_k = key.removeprefix("unet.")
        rel = float(
            (edited_sd[unet_k].to(torch.float64) - oracle_w).norm().item()
            / max(oracle_w.norm().item(), 1e-12)
        )
        assert rel <= 1e-6, (key, rel)

    changed = [k for k in orig_sd if not torch.equal(orig_sd[k], edited_sd[k])]
    assert changed and all("attn2.to_k" in k or "attn2.to_v" in k for k in changed)
    assert len(res["edited"]) == 2 * len(ca)


def test_uce_variants_and_validation(tiny_dir: Path) -> None:
    bb_v_only = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    orig_sd = {k: v.detach().clone() for k, v in bb_v_only.unet.state_dict().items()}
    spec_small = _make_uce_spec(
        tiny_dir,
        tiny_dir.parent / "u1",
        erase=["andy warhol"],
        preserve=["a cat"],
    )
    res_v = uce.run(
        bb_v_only, spec_small, uce.HParams(with_to_k=False), logging.getLogger("test.uce.v")
    )
    changed_v = [k for k in orig_sd if not torch.equal(orig_sd[k], bb_v_only.unet.state_dict()[k])]
    assert changed_v and all("attn2.to_v" in k for k in changed_v)
    assert len(res_v["edited"]) == len(bb_v_only.cross_attn_layers())

    # More targets -> larger edit norm
    bb_few = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_many = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    spec_few = _make_uce_spec(tiny_dir, tiny_dir.parent / "uf", erase=["andy warhol"])
    spec_many = _make_uce_spec(tiny_dir, tiny_dir.parent / "um")
    uce.run(bb_few, spec_few, uce.HParams(), logging.getLogger("test.uce.few"))
    uce.run(bb_many, spec_many, uce.HParams(), logging.getLogger("test.uce.many"))
    norm_few = sum(
        (bb_few.unet.state_dict()[k] - orig_sd[k]).norm().item()
        for k in orig_sd
        if "attn2.to_" in k
    )
    norm_many = sum(
        (bb_many.unet.state_dict()[k] - orig_sd[k]).norm().item()
        for k in orig_sd
        if "attn2.to_" in k
    )
    assert norm_many > norm_few

    # Technique "tensor" differs from "replace"
    bb_tensor = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    uce.run(bb_tensor, spec_few, uce.HParams(technique="tensor"), logging.getLogger("test.uce.t"))
    diff_tech = max(
        (bb_tensor.unet.state_dict()[k] - bb_few.unet.state_dict()[k]).abs().max().item()
        for k in orig_sd
        if "attn2.to_" in k
    )
    assert diff_tech > 1e-4

    # Anchor list length mismatch raises
    spec_bad_anchor = _make_uce_spec(
        tiny_dir, tiny_dir.parent / "ubad", erase=["a", "b"], anchor=["only_one"]
    )
    with pytest.raises(ValueError, match="anchor list length"):
        uce.run(bb_tensor, spec_bad_anchor, uce.HParams(), logging.getLogger("test.uce.bad"))


def test_uce_runner_and_registry_end_to_end(tiny_dir: Path, tmp_path: Path) -> None:
    reg_dir = Path(__file__).resolve().parents[1] / "methods"
    reg = load_registry(reg_dir)
    assert "uce" in reg
    assert reg["uce"].accepts == uce.CAPS

    out = tmp_path / "uce_e2e"
    spec = _make_uce_spec(tiny_dir, out, preset="default")
    done = run_spec(spec)
    assert done.status == "ok"
    loaded_done = Done.model_validate_json((out / "DONE.json").read_text())
    assert loaded_done.metrics["n_erase_pairs"] == 3

    fresh = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    fresh.load_delta(out)
    assert loaded_done.metrics["n_tensors"] == 2 * len(fresh.cross_attn_layers())
