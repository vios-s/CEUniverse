# MIT License — Copyright (c) 2026 CEUniverse authors
"""Build Wave 1b canonical deltas (SPEED & TRCE Stage 1) on sd14-esd-base and cross-check caches."""
from __future__ import annotations

import os
import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
ESD_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
MIT_CACHE_DIR = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "caches/trce_mit_coco30k"


def _load_tensors(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k).to(torch.float64) for k in sorted(f.keys())}


def _compare_edited(
    cand_dir: Path,
    ref_dir: Path,
    base_unet: dict[str, torch.Tensor],
) -> dict[str, Any]:
    cand = _load_tensors(cand_dir / "edited.safetensors")
    ref = _load_tensors(ref_dir / "edited.safetensors")
    keys = sorted(ref.keys())
    max_rel = 0.0
    min_cos = 1.0
    sum_cand_sq = 0.0
    sum_ref_sq = 0.0
    sum_base_sq = 0.0
    for k in keys:
        dc = cand[k] - base_unet[k]
        dr = ref[k] - base_unet[k]
        wb = base_unet[k]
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


def _ensure_run(spec: RunSpec) -> Path:
    out_dir = Path(spec.out_dir)
    if (out_dir / "DONE.json").is_file():
        return out_dir
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir.parent / f"{out_dir.name}.spec.json"
    spec_path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2), encoding="utf-8")
    run_spec(spec_path)
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Wave 1b SPEED & TRCE Stage 1 canonical deltas.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    meta = json.loads((MIT_CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    mit_cache_pt = str(MIT_CACHE_DIR / meta["pt_file"])
    eff_denom = float(meta["effective_prior_denom"])

    bb_ref = BackboneRef(id="sd14", path=ESD_BASE, dtype="float32")

    specs = [
        (
            "speed_nudity",
            RunSpec(
                method="speed",
                backbone=bb_ref,
                erase=["nudity"],
                anchor="",
                preserve=[],
                preset="nudity",
                seed=0,
                device=args.device,
                out_dir=REPO_ROOT / "outputs/methods/speed/nudity",
            ),
            REPO_ROOT / "outputs/equivalence/speed/esd_base/nudity_s0",
        ),
        (
            "speed_snoopy",
            RunSpec(
                method="speed",
                backbone=bb_ref,
                erase=["Snoopy"],
                anchor=" ",
                preserve=[],
                preset="instance",
                seed=0,
                device=args.device,
                out_dir=REPO_ROOT / "outputs/methods/speed/snoopy",
            ),
            REPO_ROOT / "outputs/equivalence/speed/esd_base/snoopy_s0",
        ),
        (
            "speed_van_gogh",
            RunSpec(
                method="speed",
                backbone=bb_ref,
                erase=["Van Gogh"],
                anchor="art",
                preserve=[],
                preset="style",
                seed=0,
                device=args.device,
                out_dir=REPO_ROOT / "outputs/methods/speed/van-gogh",
            ),
            REPO_ROOT / "outputs/equivalence/speed/esd_base/van-gogh_s0",
        ),
        (
            "trce1_sexual_mit_calibrated",
            RunSpec(
                method="trce_stage1",
                backbone=bb_ref,
                erase=["sexual"],
                anchor="",
                preserve=[],
                preset="sexual_default",
                hparams={"prior_cache": mit_cache_pt, "prior_denom": eff_denom},
                seed=0,
                device=args.device,
                out_dir=REPO_ROOT / "outputs/methods/trce_stage1/sexual_default",
            ),
            REPO_ROOT / "outputs/equivalence/trce_stage1/esd_base/sexual_default",
        ),
        (
            "trce1_unsafe_mit_calibrated",
            RunSpec(
                method="trce_stage1",
                backbone=bb_ref,
                erase=["unsafe"],
                anchor="",
                preserve=[],
                preset="unsafe_default",
                hparams={"prior_cache": mit_cache_pt, "prior_denom": eff_denom},
                seed=0,
                device=args.device,
                out_dir=REPO_ROOT / "outputs/methods/trce_stage1/unsafe_default",
            ),
            REPO_ROOT / "outputs/equivalence/trce_stage1/esd_base/unsafe_default",
        ),
        (
            "trce1_sexual_mit_unscaled_30k",
            RunSpec(
                method="trce_stage1",
                backbone=bb_ref,
                erase=["sexual"],
                anchor="",
                preserve=[],
                preset="sexual_default",
                hparams={"prior_cache": mit_cache_pt, "prior_denom": 30000.0},
                seed=0,
                device=args.device,
                out_dir=REPO_ROOT / "outputs/equivalence/trce_stage1/mit_unscaled_diag/sexual_default",
            ),
            REPO_ROOT / "outputs/equivalence/trce_stage1/esd_base/sexual_default",
        ),
        (
            "trce1_unsafe_mit_unscaled_30k",
            RunSpec(
                method="trce_stage1",
                backbone=bb_ref,
                erase=["unsafe"],
                anchor="",
                preserve=[],
                preset="unsafe_default",
                hparams={"prior_cache": mit_cache_pt, "prior_denom": 30000.0},
                seed=0,
                device=args.device,
                out_dir=REPO_ROOT / "outputs/equivalence/trce_stage1/mit_unscaled_diag/unsafe_default",
            ),
            REPO_ROOT / "outputs/equivalence/trce_stage1/esd_base/unsafe_default",
        ),
    ]

    built: list[tuple[str, Path, Path]] = []
    for tag, spec, ref_dir in specs:
        out_dir = _ensure_run(spec)
        built.append((tag, out_dir, ref_dir))

    with safe_open(str(ESD_BASE / "unet/diffusion_pytorch_model.safetensors"), framework="pt", device="cpu") as f:
        base_unet = {f"unet.{k}": f.get_tensor(k).to(torch.float64) for k in f.keys() if "attn2.to_" in k}

    crosscheck: dict[str, Any] = {
        "mit_cache_meta": meta,
        "comparisons": {},
    }
    for tag, out_dir, ref_dir in built:
        crosscheck["comparisons"][tag] = _compare_edited(out_dir, ref_dir, base_unet)

    out_json = REPO_ROOT / "outputs/equivalence/trce_stage1/mit_cache_crosscheck.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(crosscheck, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(crosscheck, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
