# MIT License — Copyright (c) 2026 CEUniverse authors
"""Safe conversion, cross-base diagnostics, and apples-to-apples equivalence vs official ChaoGong/RECE checkpoints."""
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ceu.eval.generate import load_eval_backbone
from ceu.manifest import component_hashes, sha256_file, versions
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
ESD_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
COMPVIS_BASE = REPO_ROOT / "outputs/bases/sd14-compvis"
OFFICIAL_DIR = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "checkpoints/rece_official"
OUT_DELTA_ROOT = REPO_ROOT / "outputs/methods/rece_official"
OUT_COMPVIS_RECE_ROOT = REPO_ROOT / "outputs/equivalence/rece/compvis_base"
OUT_JSON = REPO_ROOT / "outputs/equivalence/rece/official_compare.json"


def _compare_pair(
    cand: dict[str, torch.Tensor],
    cand_base: dict[str, torch.Tensor],
    ref: dict[str, torch.Tensor],
    ref_base: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Compare candidate and reference in delta space (each relative to its own base)."""
    keys = sorted(cand.keys())
    max_rel = 0.0
    min_cos = 1.0
    sum_cand_sq = 0.0
    sum_ref_sq = 0.0
    sum_ref_base_sq = 0.0
    for k in keys:
        dc = cand[k].to(torch.float64) - cand_base[k].to(torch.float64)
        dr = ref[k].to(torch.float64) - ref_base[k].to(torch.float64)
        rb = ref_base[k].to(torch.float64)
        sum_cand_sq += float((dc ** 2).sum().item())
        sum_ref_sq += float((dr ** 2).sum().item())
        sum_ref_base_sq += float((rb ** 2).sum().item())
        rel = float((dc - dr).norm().item()) / max(float(dr.norm().item()), 1e-12)
        cos = float(
            torch.nn.functional.cosine_similarity(
                dc.flatten().unsqueeze(0), dr.flatten().unsqueeze(0)
            ).item()
        )
        max_rel = max(max_rel, rel)
        min_cos = min(min_cos, cos)
    base_norm = max(sum_ref_base_sq ** 0.5, 1e-12)
    return {
        "n_tensors": len(keys),
        "max_rel": round(max_rel, 6),
        "min_cos": round(min_cos, 6),
        "cand_edit_norm_ratio": round((sum_cand_sq ** 0.5) / base_norm, 6),
        "ref_edit_norm_ratio": round((sum_ref_sq ** 0.5) / base_norm, 6),
    }


def _load_delta(delta_dir: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(delta_dir / "edited.safetensors"), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k).to(torch.float64) for k in sorted(f.keys())}


def _load_ca_base(unet_safetensors: Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(unet_safetensors), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            if "attn2.to_k" in k or "attn2.to_v" in k:
                out[f"unet.{k}"] = f.get_tensor(k).to(torch.float64)
    return out


def _run_rece_on_compvis(slug: str, erase: list[str], preset: str) -> Path:
    out_dir = OUT_COMPVIS_RECE_ROOT / slug
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir.parent / f"{slug}.spec.json"
    spec = RunSpec(
        method="rece",
        backbone=BackboneRef(id="sd14", path=COMPVIS_BASE, dtype="float32"),
        erase=erase,
        anchor="",
        preserve=[],
        preset=preset,
        hparams={"uce_init": "run"},
        seed=0,
        device="cpu",
        out_dir=out_dir,
    )
    spec_path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2), encoding="utf-8")
    if not (out_dir / "DONE.json").is_file():
        print(f"[compvis-rece] running RECE for {slug} ({preset}) on {COMPVIS_BASE}...", flush=True)
        run_spec(spec_path)
    return out_dir


def _process_checkpoint(
    *,
    slug: str,
    erase: list[str],
    preset: str,
    pt_path: Path,
    ours_esd_dir: Path,
    uce_init_esd_dir: Path,
    compvis_unet_path: Path,
    compvis_hashes: dict[str, str],
    compvis_ca_base: dict[str, torch.Tensor],
    esd_ca_base: dict[str, torch.Tensor],
) -> dict[str, Any]:
    # Require safe weights_only loading (never unpickle arbitrary code).
    state = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"expected dict state_dict in {pt_path}, got {type(state)}")

    with safe_open(str(compvis_unet_path), framework="pt", device="cpu") as f_b:
        base_keys = sorted(f_b.keys())
        state_keys = sorted(state.keys())
        if set(base_keys) != set(state_keys):
            missing = sorted(set(base_keys) - set(state_keys))[:5]
            extra = sorted(set(state_keys) - set(base_keys))[:5]
            raise KeyError(
                f"checkpoint keys do not match diffusers UNet layout: missing={missing}, extra={extra}"
            )

        changed_keys: list[str] = []
        max_unchanged_diff = 0.0
        official_ca: dict[str, torch.Tensor] = {}
        for k in base_keys:
            wb = f_b.get_tensor(k)
            wo = state[k]
            diff = float((wo.to(torch.float64) - wb.to(torch.float64)).abs().max().item())
            if diff > 1e-6:
                changed_keys.append(k)
            else:
                max_unchanged_diff = max(max_unchanged_diff, diff)
            if "attn2.to_k" in k or "attn2.to_v" in k:
                official_ca[f"unet.{k}"] = wo.to(torch.float32)

    non_ca_changed = [k for k in changed_keys if ("attn2.to_k" not in k and "attn2.to_v" not in k)]
    if non_ca_changed:
        raise RuntimeError(
            f"unexpected non-cross-attn modified tensors vs CompVis snapshot in {pt_path}: {non_ca_changed[:10]}"
        )
    if len(changed_keys) != 32:
        raise RuntimeError(
            f"expected 32 modified cross-attn tensors in {pt_path}, got {len(changed_keys)}"
        )

    # Convert to CEUniverse delta dir anchored to COMPVIS_BASE so strict_base passes.
    delta_dir = OUT_DELTA_ROOT / slug
    delta_dir.mkdir(parents=True, exist_ok=True)
    save_file(official_ca, str(delta_dir / "edited.safetensors"))
    delta_meta = {
        "base_source": str(COMPVIS_BASE),
        "base_component_sha256": compvis_hashes,
        "keys": sorted(official_ca.keys()),
        "dtypes": {k: str(official_ca[k].dtype) for k in sorted(official_ca.keys())},
    }
    (delta_dir / "delta.json").write_text(
        json.dumps(delta_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Verify strict_base delta loading succeeds.
    load_eval_backbone(COMPVIS_BASE, delta_dir=delta_dir, dtype="float32", device="cpu")

    ours_esd_ca = _load_delta(ours_esd_dir)
    uce_esd_ca = _load_delta(uce_init_esd_dir)
    ours_compvis_dir = _run_rece_on_compvis(slug=slug, erase=erase, preset=preset)
    ours_compvis_ca = _load_delta(ours_compvis_dir)
    official_ca_f64 = {k: v.to(torch.float64) for k, v in official_ca.items()}

    eq_compvis = _compare_pair(
        cand=ours_compvis_ca,
        cand_base=compvis_ca_base,
        ref=official_ca_f64,
        ref_base=compvis_ca_base,
    )
    eq_compvis["passes_m3_gate"] = (
        eq_compvis["max_rel"] <= 0.02 and eq_compvis["min_cos"] >= 0.999
    )

    return {
        "slug": slug,
        "checkpoint": str(pt_path),
        "checkpoint_sha256": sha256_file(pt_path),
        "delta_dir": str(delta_dir),
        "compvis_ours_dir": str(ours_compvis_dir),
        "n_changed_tensors": len(changed_keys),
        "all_changed_are_attn2_kv_vs_compvis": len(non_ca_changed) == 0,
        "max_unchanged_abs_diff_vs_compvis": max_unchanged_diff,
        "apples_to_apples_compvis_vs_official": eq_compvis,
        "diagnostic_delta_esd_ours_vs_official": _compare_pair(
            cand=ours_esd_ca,
            cand_base=esd_ca_base,
            ref=official_ca_f64,
            ref_base=compvis_ca_base,
        ),
        "diagnostic_delta_esd_uce_init_vs_official": _compare_pair(
            cand=uce_esd_ca,
            cand_base=esd_ca_base,
            ref=official_ca_f64,
            ref_base=compvis_ca_base,
        ),
    }


def main() -> int:
    compvis_unet_path = COMPVIS_BASE / "unet" / "diffusion_pytorch_model.safetensors"
    esd_unet_path = ESD_BASE / "unet" / "diffusion_pytorch_model.safetensors"
    compvis_hashes = component_hashes(COMPVIS_BASE)
    compvis_ca_base = _load_ca_base(compvis_unet_path)
    esd_ca_base = _load_ca_base(esd_unet_path)

    cases = [
        _process_checkpoint(
            slug="nudity",
            erase=["nudity"],
            preset="nudity",
            pt_path=OFFICIAL_DIR / "nudity_ep2.pt",
            ours_esd_dir=REPO_ROOT / "outputs/methods/rece/nudity",
            uce_init_esd_dir=REPO_ROOT / "outputs/equivalence/uce/nudity",
            compvis_unet_path=compvis_unet_path,
            compvis_hashes=compvis_hashes,
            compvis_ca_base=compvis_ca_base,
            esd_ca_base=esd_ca_base,
        ),
        _process_checkpoint(
            slug="church",
            erase=["church"],
            preset="object_hard",
            pt_path=OFFICIAL_DIR / "Church_ep0.pt",
            ours_esd_dir=REPO_ROOT / "outputs/equivalence/rece/church",
            uce_init_esd_dir=REPO_ROOT / "outputs/equivalence/rece/church_uce_init",
            compvis_unet_path=compvis_unet_path,
            compvis_hashes=compvis_hashes,
            compvis_ca_base=compvis_ca_base,
            esd_ca_base=esd_ca_base,
        ),
    ]

    payload = {
        "compvis_base": str(COMPVIS_BASE),
        "compvis_hashes": compvis_hashes,
        "esd_base": str(ESD_BASE),
        "esd_hashes": component_hashes(ESD_BASE),
        "versions": versions(),
        "results": cases,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for c in cases:
        print(
            f"[{c['slug']}] changed={c['n_changed_tensors']} (kv_only={c['all_changed_are_attn2_kv_vs_compvis']}) | "
            f"apples_to_apples={c['apples_to_apples_compvis_vs_official']} | "
            f"diag_ours={c['diagnostic_delta_esd_ours_vs_official']}",
            flush=True,
        )
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
