# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real-weight equivalence check: CEUniverse RECE vs literal RECE reference (float64-gated + float32 diagnostics)."""
from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from ceu.backbones.base import load_backbone
from ceu.manifest import versions
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests"))
from reference.rece_reference import rece_reference_edit  # noqa: E402

SD14_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
UCE_NUDITY_DIR = REPO_ROOT / "outputs/equivalence/uce/nudity"
OUT_ROOT = REPO_ROOT / "outputs/equivalence/rece"

MAX_REL_TOL = 0.02
MIN_COS_TOL = 0.999


def _extract_ca_weights(bb: Any, with_to_k: bool = True) -> dict[str, torch.Tensor]:
    ca = bb.cross_attn_layers()
    mats = [l.to_v for l in ca] + ([l.to_k for l in ca] if with_to_k else [])
    id_to_name = {id(m): n for n, m in bb.unet.named_modules()}
    return {f"unet.{id_to_name[id(p)]}.weight": p.weight.detach().to(torch.float64).clone() for p in mats}


def _compare_maps(
    ours: dict[str, torch.Tensor],
    theirs: dict[str, torch.Tensor],
    base: dict[str, torch.Tensor],
) -> dict[str, Any]:
    max_rel = 0.0
    min_cos = 1.0
    keys = sorted(ours.keys())
    has_nan_or_inf = False
    sum_edit_sq = 0.0
    sum_base_sq = 0.0
    for k in keys:
        w_o = ours[k].to(torch.float64)
        w_t = theirs[k].to(torch.float64)
        w_b = base[k].to(torch.float64)
        if not torch.isfinite(w_t).all():
            has_nan_or_inf = True
        diff_edit = w_t - w_b
        sum_edit_sq += float((diff_edit ** 2).sum().item())
        sum_base_sq += float((w_b ** 2).sum().item())
        denom = float(diff_edit.norm().item())
        rel = float((w_o - w_t).norm().item()) / max(denom, 1e-12)
        cos = float(
            torch.nn.functional.cosine_similarity(
                (w_o - w_b).flatten().unsqueeze(0),
                diff_edit.flatten().unsqueeze(0),
            ).item()
        )
        max_rel = max(max_rel, rel)
        min_cos = min(min_cos, cos)
    edit_norm_ratio = (sum_edit_sq ** 0.5) / max(sum_base_sq ** 0.5, 1e-12)
    return {
        "n_tensors": len(keys),
        "max_rel": round(max_rel, 6),
        "min_cos": round(min_cos, 6),
        "edit_norm_ratio": round(edit_norm_ratio, 6),
        "has_nan_or_inf": has_nan_or_inf,
        "passed": (max_rel <= MAX_REL_TOL) and (min_cos >= MIN_COS_TOL) and (len(keys) == 32),
    }


def _ours_edit_norm_ratio(ours: dict[str, torch.Tensor], base: dict[str, torch.Tensor]) -> float:
    sum_edit_sq = sum(float(((ours[k] - base[k]) ** 2).sum().item()) for k in ours)
    sum_base_sq = sum(float((base[k] ** 2).sum().item()) for k in base)
    return round((sum_edit_sq ** 0.5) / max(sum_base_sq ** 0.5, 1e-12), 6)


def _m1_diagnostics(uce_init_dir: Path, regular_scale: float) -> dict[str, Any]:
    bb = load_backbone(BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"), device="cpu")
    bb.load_delta(uce_init_dir, strict_base=True)
    ca = bb.cross_attn_layers()
    mats = [l.to_v for l in ca] + [l.to_k for l in ca]
    d_in = mats[0].weight.shape[1]

    m1_64 = regular_scale * torch.eye(d_in, dtype=torch.float64)
    m1_32 = regular_scale * torch.eye(d_in, dtype=torch.float32)
    for m in mats:
        w64 = m.weight.detach().to(torch.float64)
        w32 = m.weight.detach().to(torch.float32)
        m1_64.add_(w64.T @ w64)
        m1_32.add_(w32.T @ w32)

    cond_m1 = float(torch.linalg.cond(m1_64).item())
    inv32 = torch.inverse(m1_32)
    eye32 = torch.eye(d_in, dtype=torch.float32)
    inv_residual_f32 = float((m1_32 @ inv32 - eye32).abs().max().item())
    return {
        "cond_M1": round(cond_m1, 2),
        "inv_residual_f32": round(inv_residual_f32, 6),
    }


def _check_case(
    *,
    slug: str,
    concept: str,
    preset: str,
    uce_init_dir: Path,
    base_weights: dict[str, torch.Tensor],
) -> dict[str, Any]:
    out_dir = OUT_ROOT / slug
    done_path = out_dir / "DONE.json"
    if done_path.is_file():
        done = Done.model_validate_json(done_path.read_text())
    else:
        spec = RunSpec(
            method="rece",
            backbone=BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"),
            erase=[concept],
            anchor="",
            preserve=[],
            preset=preset,
            hparams={"uce_init": str(uce_init_dir)},
            seed=0,
            device="cpu",
            out_dir=out_dir,
        )
        done = run_spec(spec)

    bb_ours = load_backbone(BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"), device="cpu")
    bb_ours.load_delta(out_dir, strict_base=True)
    ours_weights = _extract_ca_weights(bb_ours)
    ours_edit_ratio = _ours_edit_norm_ratio(ours_weights, base_weights)

    hp_map = {
        "nudity": dict(epochs=3, regular_scale=0.1, lamb=0.1, erase_scale=1.0, preserve_scale=0.1),
        "object_hard": dict(epochs=1, regular_scale=0.001, lamb=0.1, erase_scale=1.0, preserve_scale=0.1),
    }[preset]

    diag = _m1_diagnostics(uce_init_dir, regular_scale=float(hp_map["regular_scale"]))

    ref_results: dict[str, dict[str, Any]] = {}
    for label, ref_dtype in (("ref_float64", torch.float64), ("ref_float32", torch.float32)):
        t_ref = time.perf_counter()
        bb_ref = load_backbone(BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"), device="cpu")
        ca_ref = bb_ref.cross_attn_layers()
        mats_ref = [l.to_v for l in ca_ref] + [l.to_k for l in ca_ref]
        w0_list = [m.weight.detach().clone().to(ref_dtype) for m in mats_ref]
        bb_ref.load_delta(uce_init_dir, strict_base=True)
        ref_weights = rece_reference_edit(
            bb_ref,
            w0_list,
            erase=[concept],
            anchors=[" "],
            retain_texts=[" "],
            dtype=ref_dtype,
            **hp_map,
        )
        cmp = _compare_maps(ours_weights, ref_weights, base_weights)
        cmp["wall_seconds"] = round(time.perf_counter() - t_ref, 3)
        ref_results[label] = cmp

    f64 = ref_results["ref_float64"]
    f32 = ref_results["ref_float32"]
    return {
        "slug": slug,
        "concept": concept,
        "preset": preset,
        "uce_init": str(uce_init_dir),
        "wall_seconds": done.seconds.get("total"),
        "metrics": done.metrics,
        "ours_edit_norm_ratio": ours_edit_ratio,
        "diagnostics": diag,
        "vs_ref_float64": f64,
        "float32_original_numerics": {
            "gated": False,
            **f32,
        },
        "passed": f64["passed"],
    }


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    bb_base = load_backbone(BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"), device="cpu")
    base_weights = _extract_ca_weights(bb_base)

    church_uce_dir = OUT_ROOT / "church_uce_init"
    if not (church_uce_dir / "DONE.json").is_file():
        church_spec = RunSpec(
            method="uce",
            backbone=BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"),
            erase=["church"],
            anchor="",
            preserve=[],
            hparams={},
            seed=0,
            device="cpu",
            out_dir=church_uce_dir,
        )
        run_spec(church_spec)

    rows = [
        _check_case(
            slug="nudity",
            concept="nudity",
            preset="nudity",
            uce_init_dir=UCE_NUDITY_DIR,
            base_weights=base_weights,
        ),
        _check_case(
            slug="church",
            concept="church",
            preset="object_hard",
            uce_init_dir=church_uce_dir,
            base_weights=base_weights,
        ),
    ]
    for r in rows:
        f64 = r["vs_ref_float64"]
        f32 = r["float32_original_numerics"]
        d = r["diagnostics"]
        print(
            f"[{r['slug']}] f64 max_rel={f64['max_rel']:.6f} min_cos={f64['min_cos']:.6f} passed={f64['passed']} | "
            f"f32(ungated) max_rel={f32['max_rel']:.6f} min_cos={f32['min_cos']:.6f} "
            f"edit_ratio(ours/f64/f32)={r['ours_edit_norm_ratio']}/{f64['edit_norm_ratio']}/{f32['edit_norm_ratio']} "
            f"cond_M1={d['cond_M1']} inv_res_f32={d['inv_residual_f32']} nan_f32={f32['has_nan_or_inf']}",
            flush=True,
        )

    summary = {
        "n_cases": len(rows),
        "gate": "vs_ref_float64",
        "all_passed": all(r["passed"] for r in rows),
        "tolerances": {"max_rel": MAX_REL_TOL, "min_cos": MIN_COS_TOL},
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "versions": versions(),
        "results": rows,
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary written to {OUT_ROOT / 'summary.json'} (all_passed={summary['all_passed']})")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
