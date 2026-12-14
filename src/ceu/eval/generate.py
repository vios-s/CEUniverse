# MIT License — Copyright (c) 2026 CEUniverse authors
"""Batched, seeded image generation with sharding and atomic EVAL_DONE.json manifests."""
from __future__ import annotations

import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from ceu.backbones.base import Backbone, load_backbone
from ceu.eval.prompts import PromptItem
from ceu.manifest import device_info, git_info, peak_vram_gb, sha256_file, versions
from ceu.spec import BackboneRef


def shard_items(items: list[PromptItem], shard_idx: int, num_shards: int) -> list[PromptItem]:
    """Deterministically slice items for shard i of n (0 <= i < n)."""
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"invalid shard ({shard_idx}, {num_shards})")
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_idx]


def load_eval_backbone(
    base_path: str | Path,
    *,
    delta_dir: str | Path | None = None,
    dtype: str = "float16",
    device: str = "auto",
    strict_base: bool = True,
) -> Backbone:
    """Load base backbone and optionally attach a CEUniverse artifact directory."""
    import torch

    from ceu.eval.artifacts import attach_saved_artifact

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    bb = load_backbone(BackboneRef(id="eval", path=Path(base_path), dtype=dtype), device=dev)  # type: ignore[arg-type]
    if delta_dir is not None:
        attach_saved_artifact(bb, delta_dir, strict_base=strict_base)
    return bb


def generate(
    backbone: Backbone,
    items: list[PromptItem],
    out_dir: str | Path,
    *,
    steps: int = 50,
    guidance: float = 7.5,
    size: int = 512,
    batch_size: int = 8,
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate images atomically into out_dir, grouping by guidance scale for batching."""
    out = Path(out_dir).resolve()
    if (out / "EVAL_DONE.json").exists():
        raise FileExistsError(f"refusing to overwrite existing {out / 'EVAL_DONE.json'}")

    shard_idx, num_shards = shard
    selected = shard_items(items, shard_idx, num_shards)
    work = out.parent / f"{out.name}.partial"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    by_guidance: dict[float, list[PromptItem]] = defaultdict(list)
    for item in selected:
        g = float(item.guidance) if item.guidance is not None else float(guidance)
        by_guidance[g].append(item)

    records: list[dict[str, Any]] = []
    for g_val, group in by_guidance.items():
        imgs = backbone.sample(
            [it.prompt for it in group],
            [it.seed for it in group],
            steps=steps,
            guidance_scale=g_val,
            size=size,
            batch_size=batch_size,
        )
        for it, img in zip(group, imgs):
            rel_img = f"images/{it.id}.png"
            img.save(work / rel_img)
            rec: dict[str, Any] = {
                "id": it.id,
                "prompt": it.prompt,
                "seed": it.seed,
                "guidance": g_val,
                "steps": steps,
                "size": size,
                "image": rel_img,
            }
            if it.label is not None:
                rec["label"] = it.label
            records.append(rec)

    dt = round(time.perf_counter() - t0, 4)
    (work / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    )

    delta_sha: str | None = None
    if delta_dir is not None:
        edited_sf = Path(delta_dir) / "edited.safetensors"
        if edited_sf.is_file():
            delta_sha = sha256_file(edited_sf)

    repo_root = Path(__file__).resolve().parents[3]
    ginfo = git_info(repo_root)
    dev_str = str(getattr(backbone, "device", "cpu"))
    dinfo = device_info(dev_str)
    manifest = {
        "schema_version": "1.0",
        "kind": "eval_generate",
        "status": "ok",
        "n_images": len(records),
        "shard": {"index": shard_idx, "total": num_shards},
        "sampling_config": {
            "steps": steps,
            "default_guidance": guidance,
            "size": size,
            "batch_size": batch_size,
        },
        "prompt_file_sha256": prompt_file_sha256,
        "model": {
            "base_path": str(getattr(backbone, "source", "")),
            "base_component_sha256": getattr(backbone, "_base_hashes", {}),
            "delta_dir": str(delta_dir) if delta_dir is not None else None,
            "delta_sha256": delta_sha,
        },
        "git_sha": ginfo["sha"],
        "git_dirty_diff_sha256": ginfo["dirty_diff_sha256"],
        "versions": versions(),
        "device": dev_str,
        "gpu_product": dinfo["gpu_product"],
        "gpu_count": dinfo["gpu_count"],
        "driver_version": dinfo["driver_version"],
        "host": dinfo["host"],
        "pod_uid": dinfo["pod_uid"],
        "seconds": {"total": dt, "sec_per_image": round(dt / max(len(records), 1), 4)},
        "peak_vram_gb": peak_vram_gb(),
    }
    (work / "EVAL_DONE.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    shutil.rmtree(out, ignore_errors=True)
    work.rename(out)
    return manifest
