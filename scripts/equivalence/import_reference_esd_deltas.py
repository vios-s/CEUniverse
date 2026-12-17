# MIT License — Copyright (c) 2026 CEUniverse authors
"""Import reference 200-step ESD UNet checkpoints into CEUniverse delta directories."""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ceu.backbones.base import load_backbone  # noqa: E402
from ceu.eval.generate import load_eval_backbone  # noqa: E402
from ceu.manifest import component_hashes, sha256_file  # noqa: E402
from ceu.ops.params import select_parameters  # noqa: E402
from ceu.spec import BackboneRef  # noqa: E402

SD14_BASE = os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
TARGETS = [
    (
        "noxattn",
        os.environ.get("CEU_REF_CKPT_DIR", "assets/ref_checkpoints") + "/esd_journal/esd-extended-856d9500-78e2-4c00-a116-ffa7dd6cbb87/esd-u/nudity/step-0200/pipeline/unet/diffusion_pytorch_model.safetensors",
        REPO_ROOT / "outputs/methods/esd_reference/nudity_u200",
    ),
    (
        "xattn",
        os.environ.get("CEU_REF_CKPT_DIR", "assets/ref_checkpoints") + "/esd_journal/esd-extended-856d9500-78e2-4c00-a116-ffa7dd6cbb87/esd-x/van_gogh/step-0200/pipeline/unet/diffusion_pytorch_model.safetensors",
        REPO_ROOT / "outputs/methods/esd_reference/van_gogh_x200",
    ),
]


def main() -> int:
    bb = load_backbone(BackboneRef(id="sd14", path=Path(SD14_BASE), dtype="float32"), device="cpu")
    base_hashes = component_hashes(SD14_BASE)

    for selector, src_ckpt, out_dir in TARGETS:
        src_path = Path(src_ckpt)
        assert src_path.is_file(), f"missing {src_path}"
        state = load_file(str(src_path))
        selected_keys = list(select_parameters(bb, selector).keys())
        tensors: dict[str, torch.Tensor] = {}
        dtypes: dict[str, str] = {}
        for full_k in selected_keys:
            unet_k = full_k.removeprefix("unet.")
            t = state[unet_k].detach().cpu().contiguous().clone()
            tensors[full_k] = t
            dtypes[full_k] = str(t.dtype)

        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out_dir / "edited.safetensors"))
        meta = {
            "base_source": SD14_BASE,
            "base_component_sha256": base_hashes,
            "source_checkpoint": str(src_path),
            "source_sha256": sha256_file(src_path),
            "selector": selector,
            "keys": selected_keys,
            "dtypes": dtypes,
        }
        (out_dir / "delta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Verify load_eval_backbone loads cleanly with strict base hash check.
        bb_test = load_eval_backbone(SD14_BASE, delta_dir=out_dir, dtype="float32", device="cpu", strict_base=True)
        print(f"Imported & verified {out_dir} ({len(selected_keys)} keys, sha256={sha256_file(out_dir / 'edited.safetensors')[:12]})")
        del bb_test
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
