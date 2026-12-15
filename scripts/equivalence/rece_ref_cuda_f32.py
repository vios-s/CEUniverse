# MIT License — Copyright (c) 2026 CEUniverse authors
"""CUDA float32 numerics datapoint for RECE literal torch.inverse reference."""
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
from ceu.spec import BackboneRef

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests"))
from reference.rece_reference import rece_reference_edit  # noqa: E402

SD14_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
OUT_ROOT = REPO_ROOT / "outputs/equivalence/rece"


def _extract_ca(bb: Any) -> dict[str, torch.Tensor]:
    ca = bb.cross_attn_layers()
    mats = [l.to_v for l in ca] + [l.to_k for l in ca]
    id_to_name = {id(m): n for n, m in bb.unet.named_modules()}
    return {f"unet.{id_to_name[id(p)]}.weight": p.weight.detach().to("cpu", dtype=torch.float64).clone() for p in mats}


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for rece_ref_cuda_f32.py")
    t_all = time.perf_counter()
    bb_base = load_backbone(BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"), device="cpu")
    base_weights = _extract_ca(bb_base)

    cases = [
        (
            "nudity",
            "nudity",
            REPO_ROOT / "outputs/equivalence/uce/nudity",
            OUT_ROOT / "nudity",
            dict(epochs=3, regular_scale=0.1, lamb=0.1, erase_scale=1.0, preserve_scale=0.1),
        ),
        (
            "church",
            "church",
            OUT_ROOT / "church_uce_init",
            OUT_ROOT / "church",
            dict(epochs=1, regular_scale=0.001, lamb=0.1, erase_scale=1.0, preserve_scale=0.1),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for slug, concept, uce_init_dir, ours_dir, hp in cases:
        bb_ours = load_backbone(BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"), device="cpu")
        bb_ours.load_delta(ours_dir, strict_base=True)
        ours_weights = _extract_ca(bb_ours)

        t0 = time.perf_counter()
        bb_cuda = load_backbone(BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"), device="cuda")
        ca_cuda = bb_cuda.cross_attn_layers()
        mats_cuda = [l.to_v for l in ca_cuda] + [l.to_k for l in ca_cuda]
        w0_cuda = [m.weight.detach().clone().to(torch.float32) for m in mats_cuda]
        bb_cuda.load_delta(uce_init_dir, strict_base=True)
        ref_cuda = rece_reference_edit(
            bb_cuda,
            w0_cuda,
            erase=[concept],
            anchors=[" "],
            retain_texts=[" "],
            dtype=torch.float32,
            **hp,
        )

        max_rel = 0.0
        min_cos = 1.0
        has_nan = False
        sum_edit_sq = 0.0
        sum_base_sq = 0.0
        for k in sorted(ours_weights):
            w_o = ours_weights[k]
            w_t = ref_cuda[k].detach().to("cpu", dtype=torch.float64)
            w_b = base_weights[k]
            if not torch.isfinite(w_t).all():
                has_nan = True
            diff_edit = w_t - w_b
            sum_edit_sq += float((diff_edit ** 2).sum().item())
            sum_base_sq += float((w_b ** 2).sum().item())
            rel = float((w_o - w_t).norm().item()) / max(float(diff_edit.norm().item()), 1e-12)
            cos = float(
                torch.nn.functional.cosine_similarity(
                    (w_o - w_b).flatten().unsqueeze(0),
                    diff_edit.flatten().unsqueeze(0),
                ).item()
            )
            max_rel = max(max_rel, rel)
            min_cos = min(min_cos, cos)

        edit_ratio = (sum_edit_sq ** 0.5) / max(sum_base_sq ** 0.5, 1e-12)
        row = {
            "slug": slug,
            "n_tensors": len(ours_weights),
            "max_rel": round(max_rel, 6),
            "min_cos": round(min_cos, 6),
            "edit_norm_ratio": round(edit_ratio, 6),
            "has_nan_or_inf": has_nan,
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
        rows.append(row)
        print(f"[{slug}] cuda_f32 {row}", flush=True)

    payload = {
        "device": "cuda",
        "dtype": "float32",
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "versions": versions(),
        "results": rows,
    }
    (OUT_ROOT / "cuda_f32.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
