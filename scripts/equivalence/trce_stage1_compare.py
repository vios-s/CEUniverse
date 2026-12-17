# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real-weight SD1.4 equivalence and cache provenance check for TRCE Stage 1."""
from __future__ import annotations

import os
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests"))

from ceu.backbones.base import load_backbone  # noqa: E402
from ceu.manifest import component_hashes, versions  # noqa: E402
from ceu.methods_nc import trce_stage1  # noqa: E402
from ceu.runner import run as run_spec  # noqa: E402
from ceu.spec import BackboneRef, RunSpec  # noqa: E402
from reference.trce_stage1_reference import trce_stage1_reference_edit  # noqa: E402

ESD_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
COMPVIS_BASE = REPO_ROOT / "outputs/bases/sd14-compvis"
CACHE_COCO = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "caches/trce/cache_coco.pt"
CONCEPTS_DIR = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "trce_concepts"
OUT_JSON = REPO_ROOT / "outputs/equivalence/trce_stage1/summary.json"


def _ordered_ca_weights(bb: Any) -> list[tuple[str, torch.Tensor]]:
    ca = bb.cross_attn_layers()
    mats = [l.to_v for l in ca] + [l.to_k for l in ca]
    id_to_name = {id(m): n for n, m in bb.unet.named_modules()}
    return [(f"unet.{id_to_name[id(m)]}.weight", m.weight.detach().to(torch.float64)) for m in mats]


def _check_cache_provenance(cache: dict[str, torch.Tensor]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tag, base_path in [("esd_base", ESD_BASE), ("compvis_base", COMPVIS_BASE)]:
        bb = load_backbone(BackboneRef(id="sd14", path=base_path, dtype="float32"), device="cpu")
        ordered = _ordered_ca_weights(bb)
        rels: list[float] = []
        for idx, (_, w0) in enumerate(ordered):
            p1 = cache[f"{idx}_for_mat1"].to(torch.float64)
            p2 = cache[f"{idx}_for_mat2"].to(torch.float64)
            est = w0 @ p2
            rel = float((p1 - est).norm().item() / max(p1.norm().item(), 1e-12))
            rels.append(rel)
        out[tag] = {
            "mean_mat1_residual_rel": round(sum(rels) / len(rels), 8),
            "max_mat1_residual_rel": round(max(rels), 8),
        }
    return out


def _compare_pair(
    cand: dict[str, torch.Tensor],
    ref: dict[str, torch.Tensor],
    base: dict[str, torch.Tensor],
) -> dict[str, Any]:
    keys = sorted(ref.keys())
    max_rel = 0.0
    min_cos = 1.0
    sum_cand_sq = 0.0
    sum_ref_sq = 0.0
    sum_base_sq = 0.0
    for k in keys:
        dc = cand[k].to(torch.float64) - base[k]
        dr = ref[k].to(torch.float64) - base[k]
        wb = base[k]
        sum_cand_sq += float((dc ** 2).sum().item())
        sum_ref_sq += float((dr ** 2).sum().item())
        sum_base_sq += float((wb ** 2).sum().item())
        rel = float((dc - dr).norm().item()) / max(float(dr.norm().item()), 1e-12)
        cos = float(
            torch.nn.functional.cosine_similarity(
                dc.flatten().unsqueeze(0), dr.flatten().unsqueeze(0)
            ).item()
        )
        max_rel = max(max_rel, rel)
        min_cos = min(min_cos, cos)
    bn = max(sum_base_sq ** 0.5, 1e-12)
    return {
        "n_tensors": len(keys),
        "max_rel": round(max_rel, 6),
        "min_cos": round(min_cos, 6),
        "cand_edit_norm_ratio": round((sum_cand_sq ** 0.5) / bn, 6),
        "ref_edit_norm_ratio": round((sum_ref_sq ** 0.5) / bn, 6),
    }


def _load_delta(out_dir: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(out_dir / "edited.safetensors"), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k).to(torch.float64) for k in sorted(f.keys())}


def _run_preset(
    *,
    preset: str,
    erase_label: str,
    base_tag: str,
    base_path: Path,
    cache: dict[str, torch.Tensor],
    preserve_scale: float,
    concepts_json: Path,
) -> dict[str, Any]:
    out_dir = REPO_ROOT / f"outputs/equivalence/trce_stage1/{base_tag}/{preset}"
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir.parent / f"{preset}.spec.json"
    spec = RunSpec(
        method="trce_stage1",
        backbone=BackboneRef(id="sd14", path=base_path, dtype="float32"),
        erase=[erase_label],
        anchor="",
        preserve=[],
        preset=preset,
        seed=0,
        device="cpu",
        out_dir=out_dir,
    )
    spec_path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2), encoding="utf-8")
    if not (out_dir / "DONE.json").is_file():
        done = run_spec(spec_path)
        wall_s = float(done.seconds.get("total", 0.0))
    else:
        wall_s = float(json.loads((out_dir / "DONE.json").read_text())["seconds"].get("total", 0.0))

    ours_w = _load_delta(out_dir)

    bb_ref = load_backbone(BackboneRef(id="sd14", path=base_path, dtype="float32"), device="cpu")
    base_w = dict(_ordered_ca_weights(bb_ref))
    hp = trce_stage1.HParams(
        concept_num=20,
        augment_num=15,
        preserve_scale=preserve_scale,
        concepts_json=str(concepts_json),
        prior_cache=str(CACHE_COCO),
    )
    aug_pairs = trce_stage1._build_augmented_pairs(trce_stage1._resolve_concept_pairs(spec, hp), hp)

    ref64 = trce_stage1_reference_edit(
        bb_ref,
        augmented_pairs=aug_pairs,
        prior_cache_dict=cache,
        with_to_k=True,
        preserve_scale=preserve_scale,
        lamb=0.0,
        weight_scale=[0.0, 1.0, 0.0, 0.0],
        dtype=torch.float64,
    )
    ref32 = trce_stage1_reference_edit(
        bb_ref,
        augmented_pairs=aug_pairs,
        prior_cache_dict=cache,
        with_to_k=True,
        preserve_scale=preserve_scale,
        lamb=0.0,
        weight_scale=[0.0, 1.0, 0.0, 0.0],
        dtype=torch.float32,
    )

    cmp_f64 = _compare_pair(ours_w, ref64, base_w)
    cmp_f64["passes_m3_gate"] = cmp_f64["max_rel"] <= 0.02 and cmp_f64["min_cos"] >= 0.999
    cmp_f32 = _compare_pair(ours_w, ref32, base_w)
    cmp_f32["passes_m3_gate"] = cmp_f32["max_rel"] <= 0.02 and cmp_f32["min_cos"] >= 0.999

    return {
        "preset": preset,
        "base": base_tag,
        "cpu_seconds": wall_s,
        "ours_vs_ref_f64": cmp_f64,
        "ours_vs_ref_f32": cmp_f32,
    }


def main() -> int:
    cache = torch.load(str(CACHE_COCO), map_location="cpu", weights_only=True)
    provenance = _check_cache_provenance(cache)
    print("cache_coco provenance:", provenance, flush=True)

    matched_tag = (
        "compvis_base"
        if provenance["compvis_base"]["max_mat1_residual_rel"] <= provenance["esd_base"]["max_mat1_residual_rel"]
        else "esd_base"
    )
    configs = [
        ("sexual_default", "sexual", 0.01, CONCEPTS_DIR / "sexual.json"),
        ("unsafe_default", "unsafe", 0.02, CONCEPTS_DIR / "unsafe.json"),
    ]
    results = []
    bases = [("compvis_base", COMPVIS_BASE), ("esd_base", ESD_BASE)]
    for base_tag, base_path in bases:
        for preset, label, pscale, cjson in configs:
            res = _run_preset(
                preset=preset,
                erase_label=label,
                base_tag=base_tag,
                base_path=base_path,
                cache=cache,
                preserve_scale=pscale,
                concepts_json=cjson,
            )
            results.append(res)
            print(
                f"[TRCE1 {base_tag}/{preset}] f64={res['ours_vs_ref_f64']} | f32={res['ours_vs_ref_f32']}",
                flush=True,
            )

    payload = {
        "cache_coco": str(CACHE_COCO),
        "cache_provenance": provenance,
        "matched_base": matched_tag,
        "esd_hashes": component_hashes(ESD_BASE),
        "compvis_hashes": component_hashes(COMPVIS_BASE),
        "versions": versions(),
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
