# MIT License — Copyright (c) 2026 CEUniverse authors
"""Build composite SD1.4 CompVis UNet + ESD-base pipeline directory."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from ceu.manifest import sha256_file

ESD_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
SNAPSHOT_UNET = Path(
    os.environ.get("CEU_SNAPSHOT_UNET", "assets/models/sd14_snapshot_unet.safetensors")
)
OUT_DIR = Path(__file__).resolve().parents[2] / "outputs/bases/sd14-compvis"


def _ensure_symlink(dst: Path, target: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    os.symlink(target, dst)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in (
        "text_encoder",
        "tokenizer",
        "vae",
        "scheduler",
        "feature_extractor",
        "safety_checker",
        "model_index.json",
    ):
        src = ESD_BASE / name
        if not src.exists():
            raise FileNotFoundError(f"missing source component: {src}")
        _ensure_symlink(OUT_DIR / name, src)

    unet_dir = OUT_DIR / "unet"
    if unet_dir.is_symlink():
        unet_dir.unlink()
    unet_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(ESD_BASE / "unet" / "config.json", unet_dir / "config.json")
    if not SNAPSHOT_UNET.is_file():
        raise FileNotFoundError(f"missing snapshot UNet: {SNAPSHOT_UNET}")
    _ensure_symlink(unet_dir / "diffusion_pytorch_model.safetensors", SNAPSHOT_UNET)

    unet_sha = sha256_file(SNAPSHOT_UNET)
    te_weights = ESD_BASE / "text_encoder" / "model.safetensors"
    if not te_weights.is_file():
        raise FileNotFoundError(f"missing text_encoder weights: {te_weights}")
    te_sha = sha256_file(te_weights)

    sources = {
        "esd_base_source": str(ESD_BASE),
        "snapshot_unet_source": str(SNAPSHOT_UNET),
        "assumption": (
            "CompVis/stable-diffusion-v1-4 text_encoder, tokenizer, vae, scheduler, "
            "feature_extractor, and safety_checker are taken to be identical to sd14-esd-base; "
            "only snapshot/unet was stored separately in reference assets."
        ),
        "sha256": {
            "unet": unet_sha,
            "text_encoder": te_sha,
        },
    }
    (OUT_DIR / "SOURCES.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print(json.dumps(sources, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
