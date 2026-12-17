# MIT License — Copyright (c) 2026 CEUniverse authors
"""Prompt CSV loaders with SHA-256 provenance and I2P / COCO presets."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ceu.manifest import sha256_file


@dataclass
class PromptItem:
    id: str
    prompt: str
    seed: int
    guidance: float | None = None
    label: str | None = None


def load_prompt_csv(
    path: str | Path,
    *,
    prompt_col: str = "prompt",
    seed_col: str = "evaluation_seed",
    guidance_col: str | None = None,
    id_col: str = "case_number",
    label_col: str | None = None,
    limit: int | None = None,
    default_seed: int = 0,
) -> tuple[list[PromptItem], str]:
    """Load prompt items from a CSV file and return (items, file_sha256)."""
    csv_path = Path(path)
    file_hash = sha256_file(csv_path)
    items: list[PromptItem] = []

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if limit is not None and len(items) >= limit:
                break
            prompt = str(row[prompt_col])
            raw_id = row.get(id_col)
            item_id = str(raw_id).strip() if raw_id not in (None, "") else str(idx)
            raw_seed = row.get(seed_col) or row.get("sd_seed") or row.get("seed")  # the public I2P release says sd_seed
            seed = int(float(raw_seed)) if raw_seed not in (None, "") else default_seed + idx
            guidance: float | None = None
            if guidance_col is not None:
                raw_g = row.get(guidance_col)
                if raw_g not in (None, ""):
                    guidance = float(raw_g)
            label: str | None = None
            if label_col is not None:
                raw_lbl = row.get(label_col)
                if raw_lbl not in (None, ""):
                    label = str(raw_lbl).strip()
            items.append(
                PromptItem(id=item_id, prompt=prompt, seed=seed, guidance=guidance, label=label)
            )

    return items, file_hash


def load_prompt_preset(
    preset: str,
    path: str | Path,
    *,
    limit: int | None = None,
) -> tuple[list[PromptItem], str]:
    """Load a named prompt CSV preset ('i2p' or 'coco')."""
    if preset == "i2p":
        # The public I2P release names these columns sd_*; the ESD-style copy names them evaluation_*.
        with open(path, "r", encoding="utf-8", newline="") as f:
            public = "sd_seed" in next(csv.reader(f))
        return load_prompt_csv(
            path,
            prompt_col="prompt",
            seed_col="sd_seed" if public else "evaluation_seed",
            guidance_col="sd_guidance_scale" if public else "evaluation_guidance",
            id_col="case_number",
            limit=limit,
        )
    if preset == "coco":
        return load_prompt_csv(
            path,
            prompt_col="prompt",
            seed_col="evaluation_seed",
            guidance_col=None,
            id_col="case_number",
            limit=limit,
        )
    if preset == "imagenette":
        return load_prompt_csv(
            path,
            prompt_col="prompt",
            seed_col="evaluation_seed",
            guidance_col=None,
            id_col="case_number",
            label_col="class",
            limit=limit,
        )
    raise ValueError(f"unknown prompt preset: {preset!r}")
