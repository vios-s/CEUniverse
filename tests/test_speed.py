# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SPEED null-space projection editing and registry integration."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.methods import speed
from ceu.ops.closed_form import kmeans_euclidean
from ceu.registry import load_registry
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.speed_reference import speed_reference_edit


def _make_speed_spec(tiny_dir: Path, out_dir: Path, **overrides) -> RunSpec:
    data = {
        "method": "speed",
        "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
        "erase": ["Van Gogh"],
        "anchor": "art",
        "preserve": ["Claude Monet", "Pablo Picasso", "Van Gogh"],
        "hparams": {},
        "seed": 3,
        "device": "cpu",
        "out_dir": str(out_dir),
    }
    data.update(overrides)
    return RunSpec.model_validate(data)


def test_speed_matches_reference_float64_and_float32(tiny_dir: Path) -> None:
    bb_f64 = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_ref = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    spec = _make_speed_spec(tiny_dir, tiny_dir.parent / "unused_speed")
    hp = speed.HParams(params="V", retain_scale=0.7, lamb=0.5, threshold=1e-1, aug_num=4)

    # Pair exact K2, perm, and deterministic noise draws for strict oracle comparison
    null_tok = bb_ref.encode([""], grad=False).tokens[0].to(torch.float64)
    centers = kmeans_euclidean(null_tok[1:], num_clusters=hp.num_null_clusters, seed=spec.seed)
    K2 = torch.cat([null_tok[0:1], centers], dim=0).T
    perm = torch.tensor([1, 0], dtype=torch.long)

    def make_noise_fn(seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return lambda shape, dev, dt: torch.randn(shape, generator=g, device="cpu", dtype=dt).to(dev)

    res_f64 = speed._run_speed(
        bb_f64,
        spec,
        hp,
        logging.getLogger("test.speed.f64"),
        solve_dtype=torch.float64,
        keep_float64=True,
        k2_override=K2,
        perm_override=perm,
        noise_fn=make_noise_fn(99),
    )
    oracle = speed_reference_edit(
        bb_ref,
        target_concepts=spec.erase,
        anchor_concepts=["art"],
        retain_texts=spec.preserve,
        K2=K2,
        perm=perm,
        noise_fn=make_noise_fn(99),
        params="V",
        aug_num=4,
        threshold=1e-1,
        retain_scale=0.7,
        lamb=0.5,
        dtype=torch.float64,
    )

    max_abs = max(float((res_f64["weights"][k] - oracle[k]).abs().max().item()) for k in oracle)
    assert max_abs <= 1e-9, max_abs

    # End-to-end float32-cast run with same seed determinism
    bb_a = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    bb_b = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    orig_sd = {k: v.detach().clone() for k, v in bb_a.unet.state_dict().items()}
    res_a = speed.run(bb_a, spec, hp, logging.getLogger("test.speed.a"))
    speed.run(bb_b, spec, hp, logging.getLogger("test.speed.b"))
    sd_a = bb_a.unet.state_dict()
    sd_b = bb_b.unet.state_dict()
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"non-deterministic weight on {k}"

    changed = [k for k in orig_sd if not torch.equal(orig_sd[k], sd_a[k])]
    assert changed and all("attn2.to_v" in k for k in changed)
    assert len(res_a["edited"]) == len(bb_a.cross_attn_layers())


@pytest.mark.parametrize("params_mode,expected_substr", [("K", "attn2.to_k"), ("KV", "attn2.to_")])
def test_speed_param_modes_and_nudity_branch(tiny_dir: Path, params_mode: str, expected_substr: str) -> None:
    bb = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    orig = {k: v.detach().clone() for k, v in bb.unet.state_dict().items()}
    spec = _make_speed_spec(tiny_dir, tiny_dir.parent / "unused_param", erase=["nudity"], anchor="", preserve=[])
    hp = speed.HParams(params=params_mode, retain_scale=0.7, lamb=0.5, aug_num=2)
    res = speed.run(bb, spec, hp, logging.getLogger("test.speed.modes"))
    changed = [k for k in orig if not torch.equal(orig[k], bb.unet.state_dict()[k])]
    assert changed and all(expected_substr in k for k in changed)
    expected_n = len(bb.cross_attn_layers()) * (2 if params_mode == "KV" else 1)
    assert len(res["edited"]) == expected_n


def test_speed_runner_and_registry(tmp_path: Path, tiny_dir: Path) -> None:
    reg = load_registry(Path(__file__).resolve().parents[1] / "methods")
    assert "speed" in reg
    entry = reg["speed"]
    assert entry.family == "closed_form" and entry.output_kind == "delta"

    out_dir = tmp_path / "speed_run"
    spec_path = tmp_path / "speed.spec.json"
    spec = _make_speed_spec(tiny_dir, out_dir, erase=["nudity"], anchor="", preserve=[], preset="nudity")
    spec_path.write_text(spec.model_dump_json(indent=2))

    done = run_spec(spec_path)
    assert isinstance(done, Done) and done.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    bb_check = load_backbone(BackboneRef(id="tiny", path=tiny_dir, dtype="float32"), device="cpu")
    assert done.metrics["n_edited_tensors"] == len(bb_check.cross_attn_layers())
