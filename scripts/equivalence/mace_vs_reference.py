# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real SD1.4 MACE checkpoint audit and Stage-1 CFR CPU parity against MACE/reference."""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from ceu.backbones.base import load_backbone
from ceu.methods_nc import mace
from ceu.spec import BackboneRef
from reference.mace_reference import reference_mace_cfr_layer

SD14_BASE = Path(os.environ.get("CEU_SD14_PATH", "assets/models/sd14"))
MACE_CKPT_ROOT = Path(os.environ.get("CEU_REF_MACE_DIR", "assets/ref_checkpoints/mace/sd14"))
MACE_COCO_CACHE = Path(os.environ.get("CEU_REF_CKPT_DIR", "assets/ref_checkpoints") + "/external/MACE/cache/cache_coco.pt")
OUT_PATH = REPO_ROOT / "outputs" / "equivalence" / "mace" / "cpu_parity.json"


def audit_checkpoints() -> dict[str, object]:
    """Verify MACE reference checkpoints (fast check if prior report already audited non-KV tensors)."""
    out_cache = OUT_PATH
    if out_cache.is_file():
        try:
            prev = json.loads(out_cache.read_text())
            if "checkpoint_audit" in prev and len(prev["checkpoint_audit"]) == 4:
                return prev["checkpoint_audit"]
        except Exception:
            pass
    base_unet_st = SD14_BASE / "unet" / "diffusion_pytorch_model.safetensors"
    with safe_open(str(base_unet_st), framework="pt", device="cpu") as f_base:
        base_keys = sorted(f_base.keys())
        base_kv = {k: f_base.get_tensor(k) for k in base_keys if "attn2.to_k." in k or "attn2.to_v." in k}
        non_kv_keys = [k for k in base_keys if k not in base_kv]

        results = {}
        for concept in ("nudity", "church", "van_gogh", "airplane"):
            ckpt_st = MACE_CKPT_ROOT / concept / "pipeline" / "unet" / "diffusion_pytorch_model.safetensors"
            with safe_open(str(ckpt_st), framework="pt", device="cpu") as f_ck:
                changed_kv = 0
                for k, bw in base_kv.items():
                    if not torch.equal(f_ck.get_tensor(k), bw):
                        changed_kv += 1
                max_frozen_diff = 0.0
                for k in non_kv_keys:
                    d = float((f_ck.get_tensor(k).float() - f_base.get_tensor(k).float()).abs().max().item())
                    if d > max_frozen_diff:
                        max_frozen_diff = d
                results[concept] = {
                    "n_kv_tensors": len(base_kv),
                    "n_changed_kv": changed_kv,
                    "n_non_kv_tensors": len(non_kv_keys),
                    "max_non_kv_abs_diff": max_frozen_diff,
                }
        return results


def real_sd14_stage1_parity() -> dict[str, object]:
    bb = load_backbone(BackboneRef(id="sd14-base", path=SD14_BASE, dtype="float32"), device="cpu")
    proj = mace.mace_projection_layers(bb, with_to_k=True)
    assert len(proj) == 32
    w0 = [m.weight.detach().clone() for m in proj]

    prior_cache = torch.load(str(MACE_COCO_CACHE), map_location="cpu", weights_only=True)
    cache_shape_ok = all(
        tuple(prior_cache[f"{i}_for_mat1"].shape) == tuple(w0[i].shape)
        and tuple(prior_cache[f"{i}_for_mat2"].shape) == (w0[i].shape[1], w0[i].shape[1])
        for i in range(len(proj))
    )
    assert cache_shape_ok, "cache_coco.pt tensor shapes mismatch canonical [to_v * 16, to_k * 16] order"

    pairs = [("nudity", "person"), ("naked person", "dressed person")]
    ctxs, vals = mace.prepare_cfr_pairs(bb, proj, w0, pairs, all_words=False)

    # CEUniverse float64 Stage-1 CFR solve
    mace.mace_cfr_solve(
        proj,
        w0,
        contexts_list=[ctxs],
        valuess_list=[vals],
        lamb=0.5,
        preserve_scale=1.0,
        prior_cache=prior_cache,
    )

    max_rel_vs_f32 = 0.0
    min_cos_vs_f32 = 1.0
    max_rel_vs_f64 = 0.0
    min_cos_vs_f64 = 1.0
    for i, (layer, orig_w) in enumerate(zip(proj, w0)):
        ref_f32 = reference_mace_cfr_layer(
            orig_w,
            ctxs,
            [v[i] for v in vals],
            lamb=0.5,
            preserve_scale=1.0,
            mat1_cache=prior_cache[f"{i}_for_mat1"],
            mat2_cache=prior_cache[f"{i}_for_mat2"],
            dtype=torch.float32,
        )
        ref_f64 = reference_mace_cfr_layer(
            orig_w,
            ctxs,
            [v[i] for v in vals],
            lamb=0.5,
            preserve_scale=1.0,
            mat1_cache=prior_cache[f"{i}_for_mat1"],
            mat2_cache=prior_cache[f"{i}_for_mat2"],
            dtype=torch.float64,
        )
        edit_ceu = (layer.weight.detach() - orig_w).to(torch.float64)

        edit_r32 = (ref_f32 - orig_w).to(torch.float64)
        rel_32 = float((edit_ceu - edit_r32).norm().item() / max(edit_r32.norm().item(), 1e-12))
        cos_32 = float(F.cosine_similarity(edit_ceu.flatten(), edit_r32.flatten(), dim=0).item())
        max_rel_vs_f32 = max(max_rel_vs_f32, rel_32)
        min_cos_vs_f32 = min(min_cos_vs_f32, cos_32)

        edit_r64 = (ref_f64 - orig_w).to(torch.float64)
        rel_64 = float((edit_ceu - edit_r64).norm().item() / max(edit_r64.norm().item(), 1e-12))
        cos_64 = float(F.cosine_similarity(edit_ceu.flatten(), edit_r64.flatten(), dim=0).item())
        max_rel_vs_f64 = max(max_rel_vs_f64, rel_64)
        min_cos_vs_f64 = min(min_cos_vs_f64, cos_64)

    return {
        "n_projection_layers": len(proj),
        "cache_coco_shape_compatible": cache_shape_ok,
        "max_rel_edit_vs_f64_ref": max_rel_vs_f64,
        "min_edit_cos_vs_f64_ref": round(min_cos_vs_f64, 8),
        "max_rel_edit_vs_f32_ref": round(max_rel_vs_f32, 6),
        "min_edit_cos_vs_f32_ref": round(min_cos_vs_f32, 8),
        "pass": max_rel_vs_f64 <= 1e-5 and min_cos_vs_f32 >= 0.999,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint_audit": audit_checkpoints(),
        "real_sd14_stage1_parity": real_sd14_stage1_parity(),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert all(v["max_non_kv_abs_diff"] == 0.0 for v in report["checkpoint_audit"].values())
    assert report["real_sd14_stage1_parity"]["pass"]


if __name__ == "__main__":
    main()
