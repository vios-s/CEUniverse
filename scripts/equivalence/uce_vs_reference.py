# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real-weight equivalence check: CEUniverse UCE vs 14 reference erase-eval UCE checkpoints."""
from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from ceu.manifest import versions
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec

SD14_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
REFERENCE_UCE_ROOT = Path(
    os.environ.get("CEU_REF_ERASE_EVAL_DIR", "assets/ref_checkpoints/erase_eval/sd14")
)
OUT_ROOT = Path(__file__).resolve().parents[2] / "outputs/equivalence/uce"

MAX_REL_TOL = 0.02
MIN_COS_TOL = 0.999


def _compare_weights(ours_path: Path, theirs_path: Path, base_unet_path: Path) -> dict[str, Any]:
    with safe_open(str(ours_path), framework="pt", device="cpu") as f_o:
        ours_keys = sorted(f_o.keys())
        ours = {k: f_o.get_tensor(k).to(torch.float64) for k in ours_keys}

    max_rel = 0.0
    min_cos = 1.0
    with (
        safe_open(str(theirs_path), framework="pt", device="cpu") as f_t,
        safe_open(str(base_unet_path), framework="pt", device="cpu") as f_b,
    ):
        for k in ours_keys:
            raw_k = k.removeprefix("unet.")
            w_o = ours[k]
            w_t = f_t.get_tensor(raw_k).to(torch.float64)
            w_b = f_b.get_tensor(raw_k).to(torch.float64)

            diff_edit = w_t - w_b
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

    passed = (max_rel <= MAX_REL_TOL) and (min_cos >= MIN_COS_TOL) and (len(ours_keys) == 32)
    return {
        "n_tensors": len(ours_keys),
        "max_rel": round(max_rel, 6),
        "min_cos": round(min_cos, 6),
        "passed": passed,
    }


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    base_unet_path = SD14_BASE / "unet" / "diffusion_pytorch_model.safetensors"
    concept_dirs = sorted(p.parent for p in REFERENCE_UCE_ROOT.glob("*/uce/diffusion_pytorch_model.safetensors"))
    if len(concept_dirs) != 14:
        raise RuntimeError(f"expected 14 reference UCE checkpoints, found {len(concept_dirs)}")

    rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for uce_dir in concept_dirs:
        slug = uce_dir.parent.name
        concept = slug.replace("-", " ")
        out_dir = OUT_ROOT / slug
        done_path = out_dir / "DONE.json"
        if done_path.is_file():
            done = Done.model_validate_json(done_path.read_text())
        else:
            spec = RunSpec(
                method="uce",
                backbone=BackboneRef(id="sd14", path=SD14_BASE, dtype="float32"),
                erase=[concept],
                anchor="",
                preserve=[],
                hparams={},
                seed=0,
                device="cpu",
                out_dir=out_dir,
            )
            done = run_spec(spec)

        cmp = _compare_weights(
            out_dir / "edited.safetensors",
            uce_dir / "diffusion_pytorch_model.safetensors",
            base_unet_path,
        )
        row = {
            "slug": slug,
            "concept": concept,
            "wall_seconds": done.seconds.get("total"),
            "base_unet_sha256": done.base_component_sha256s.get("unet"),
            "versions": done.versions,
            **cmp,
        }
        rows.append(row)
        print(
            f"[{slug}] n={row['n_tensors']} max_rel={row['max_rel']:.6f} "
            f"min_cos={row['min_cos']:.6f} passed={row['passed']} ({row['wall_seconds']}s)",
            flush=True,
        )

    all_passed = all(r["passed"] for r in rows)
    summary = {
        "n_concepts": len(rows),
        "all_passed": all_passed,
        "tolerances": {"max_rel": MAX_REL_TOL, "min_cos": MIN_COS_TOL},
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "versions": versions(),
        "results": rows,
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Summary written to {OUT_ROOT / 'summary.json'} (all_passed={all_passed})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
