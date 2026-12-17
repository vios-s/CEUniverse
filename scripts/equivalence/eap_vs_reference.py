# MIT License — Copyright (c) 2026 CEUniverse authors
"""Streaming real-weight SD1.4 tensor audit against reference EAP checkpoints."""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from ceu.backbones.base import load_backbone
from ceu.ops.params import select_parameters
from ceu.spec import BackboneRef

BASE_SD14 = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
CKPT_ROOT = Path(os.environ.get("CEU_REF_ERASE_EVAL_DIR", "assets/ref_checkpoints/erase_eval/sd14"))
OUT_DIR = Path(__file__).resolve().parents[2] / "outputs/equivalence/eap"


def main() -> int:
    if not BASE_SD14.exists():
        print("Missing SD1.4 base model.", file=sys.stderr)
        return 1

    bb = load_backbone(BackboneRef(id="sd14", path=BASE_SD14, dtype="float32"), device="cpu")
    xattn_names = {k.removeprefix("unet.") for k in select_parameters(bb, "xattn")}
    unet_sd = {k: v.detach().cpu() for k, v in bb.unet.state_dict().items()}

    results: dict[str, dict[str, object]] = {}
    for concept in ("nudity", "church", "Van-Gogh"):
        ckpt_path = CKPT_ROOT / concept / "eap" / "diffusion_pytorch_model.safetensors"
        if not ckpt_path.exists():
            results[concept] = {"status": "missing", "path": str(ckpt_path)}
            continue
        changed: list[str] = []
        frozen_max = 0.0
        max_rel = 0.0
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for k in keys:
                diff = (f.get_tensor(k) - unet_sd[k]).abs().max().item()
                if k in xattn_names:
                    if diff > 0:
                        changed.append(k)
                        rel = diff / max(float(unet_sd[k].abs().max().item()), 1e-12)
                        max_rel = max(max_rel, rel)
                else:
                    frozen_max = max(frozen_max, float(diff))
        assert set(changed).issubset(xattn_names)
        results[concept] = {
            "status": "ok",
            "n_keys": len(keys),
            "n_xattn_expected": len(xattn_names),
            "n_changed_xattn": len(changed),
            "max_frozen_abs_diff": frozen_max,
            "max_xattn_rel_diff": max_rel,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    all_ok = all(r.get("max_frozen_abs_diff") == 0.0 and r.get("n_changed_xattn", 0) > 0 for r in results.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
