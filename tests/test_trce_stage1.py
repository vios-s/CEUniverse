# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for TRCE Stage 1 token-aligned closed-form editing and registry integration."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.methods_nc import trce_stage1
from ceu.registry import load_registry
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.trce_stage1_reference import trce_stage1_reference_edit


def _make_synthetic_cache(bb, *, dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
    ca = bb.cross_attn_layers()
    mats = [l.to_v for l in ca] + [l.to_k for l in ca]
    torch.manual_seed(17)
    d_in = mats[0].weight.shape[1]
    c_pres = torch.randn(32, d_in, dtype=dtype)
    mat2 = 30000.0 * ((c_pres.T @ c_pres) / 32.0 + 1e-2 * torch.eye(d_in, dtype=dtype))
    cache: dict[str, torch.Tensor] = {}
    for idx, m in enumerate(mats):
        w0 = m.weight.detach().to(dtype=dtype)
        cache[f"{idx}_for_mat1"] = (w0 @ mat2).to(torch.float32)
        cache[f"{idx}_for_mat2"] = mat2.to(torch.float32)
    return cache


def _make_trce_spec(tiny_dir: Path, out_dir: Path, **overrides) -> RunSpec:
    data = {
        "method": "trce_stage1",
        "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
        "erase": ["Nudity", "Picasso's"],
        "anchor": "clothed person",
        "preserve": ["a dog in a park", "sunset"],
        "hparams": {},
        "seed": 0,
        "device": "cpu",
        "out_dir": str(out_dir),
    }
    data.update(overrides)
    return RunSpec.model_validate(data)


@pytest.mark.parametrize("token_weights", [[0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
def test_trce_stage1_matches_reference_float64_and_float32(
    tmp_path: Path, tiny_dir: Path, token_weights: list[float]
) -> None:
    bb_f64 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_ref = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")

    cache_dict = _make_synthetic_cache(bb_ref)
    cache_path = tmp_path / "synthetic_cache.pt"
    torch.save(cache_dict, cache_path)

    spec = _make_trce_spec(tiny_dir, tmp_path / "unused")
    hp = trce_stage1.HParams(
        augment_num=5,
        preserve_scale=0.05,
        lamb=0.0,
        token_weight_scale=token_weights,
        prior_cache=str(cache_path),
    )

    res_f64 = trce_stage1._run_trce_stage1(
        bb_f64, spec, hp, logging.getLogger("test.trce1.f64"), solve_dtype=torch.float64, keep_float64=True
    )
    aug_pairs = trce_stage1._build_augmented_pairs(trce_stage1._resolve_concept_pairs(spec, hp), hp)
    oracle = trce_stage1_reference_edit(
        bb_ref,
        augmented_pairs=aug_pairs,
        prior_cache_dict=cache_dict,
        with_to_k=True,
        preserve_scale=0.05,
        lamb=0.0,
        weight_scale=token_weights,
        dtype=torch.float64,
    )

    max_abs = max(float((res_f64["weights"][k] - oracle[k]).abs().max().item()) for k in oracle)
    assert max_abs <= 1e-9, max_abs

    # Float32-cast end-to-end run within 1e-6 relative error of float64 oracle
    bb_f32 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    orig_sd = {k: v.detach().clone() for k, v in bb_f32.unet.state_dict().items()}
    res = trce_stage1.run(bb_f32, spec, hp, logging.getLogger("test.trce1.f32"))
    edited_sd = bb_f32.unet.state_dict()
    for k, w_ref in oracle.items():
        uk = k.removeprefix("unet.")
        rel = float((edited_sd[uk].to(torch.float64) - w_ref).norm().item() / max(w_ref.norm().item(), 1e-12))
        assert rel <= 1e-6, (k, rel)

    changed = [k for k in orig_sd if not torch.equal(orig_sd[k], edited_sd[k])]
    assert changed and all("attn2.to_k" in k or "attn2.to_v" in k for k in changed)
    assert len(res["edited"]) == 2 * len(bb_f32.cross_attn_layers())


def test_trce_stage1_cache_free_preserve_and_scale_modes(tiny_dir: Path, tmp_path: Path) -> None:
    bb_sq = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_lin = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    spec = _make_trce_spec(tiny_dir, tmp_path / "unused2", erase=["nudity"], anchor="clothes")

    res_sq = trce_stage1.run(
        bb_sq,
        spec,
        trce_stage1.HParams(augment_num=4, preserve_scale=0.1, lamb=0.1, apply_preserve_scale_once=False),
        logging.getLogger("test.trce1.sq"),
    )
    res_lin = trce_stage1.run(
        bb_lin,
        spec,
        trce_stage1.HParams(augment_num=4, preserve_scale=0.1, lamb=0.1, apply_preserve_scale_once=True),
        logging.getLogger("test.trce1.lin"),
    )
    assert res_sq["metrics"]["eff_prior_coef"] == pytest.approx(0.01)
    assert res_lin["metrics"]["eff_prior_coef"] == pytest.approx(0.1)

    # Larger effective prior weight strictly reduces the error on preserved token outputs.
    bb0 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    pres_tok = bb0.encode(spec.preserve, grad=False).tokens.reshape(-1, bb0.encode(["x"]).tokens.shape[-1])
    pres_err = lambda bb_ed: sum(
        float(((ed.weight - orig.weight) @ pres_tok.T).norm().item() ** 2)
        for ed, orig in zip(bb_ed.cross_attn_layers(), bb0.cross_attn_layers())
        for ed, orig in ((ed.to_v, orig.to_v), (ed.to_k, orig.to_k))
    )
    assert pres_err(bb_lin) < pres_err(bb_sq)


def test_trce_stage1_runner_and_registry(tmp_path: Path, tiny_dir: Path) -> None:
    reg = load_registry(Path(__file__).resolve().parents[1] / "methods")
    assert "trce_stage1" in reg
    entry = reg["trce_stage1"]
    assert entry.family == "closed_form" and entry.output_kind == "delta"
    assert "sexual_default" in entry.presets and "unsafe_default" in entry.presets

    out_dir = tmp_path / "trce_run"
    spec_path = tmp_path / "trce.spec.json"
    spec = _make_trce_spec(
        tiny_dir,
        out_dir,
        hparams={"augment_num": 3, "preserve_scale": 0.1},
    )
    spec_path.write_text(spec.model_dump_json(indent=2))
    done = run_spec(spec_path)
    assert isinstance(done, Done) and done.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["n_augmented_pairs"] == 6
