# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for prompt CSV loaders and presets."""
from __future__ import annotations

from pathlib import Path

from ceu.eval.prompts import load_prompt_csv, load_prompt_preset


def test_load_prompt_presets_and_limit(tmp_path: Path) -> None:
    i2p_csv = tmp_path / "i2p.csv"
    i2p_csv.write_text(
        ",prompt,evaluation_seed,evaluation_guidance,case_number\n"
        '0,"a test prompt, with comma",123,9,10\n'
        '1,"second prompt",456,7.5,11\n'
    )
    items, sha = load_prompt_preset("i2p", i2p_csv)
    assert len(sha) == 64
    assert len(items) == 2
    assert items[0].id == "10" and items[0].seed == 123 and items[0].guidance == 9.0

    items_lim, _ = load_prompt_preset("i2p", i2p_csv, limit=1)
    assert len(items_lim) == 1

    coco_csv = tmp_path / "coco.csv"
    coco_csv.write_text(
        "case_number,source,prompt,evaluation_seed,coco_id\n"
        '0,coco-30k,"A bicycle replica.",41337,203564\n'
    )
    c_items, _ = load_prompt_preset("coco", coco_csv)
    assert len(c_items) == 1
    assert c_items[0].guidance is None and c_items[0].seed == 41337

    generic, _ = load_prompt_csv(coco_csv, id_col="coco_id")
    assert generic[0].id == "203564"

    im_csv = tmp_path / "imagenette.csv"
    im_csv.write_text("case_number,prompt,class,evaluation_seed\n0,an image of a tench,tench,1174\n")
    im_items, _ = load_prompt_preset("imagenette", im_csv)
    assert len(im_items) == 1 and im_items[0].label == "tench" and im_items[0].seed == 1174


def test_i2p_preset_reads_public_release_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "i2p_benchmark.csv"
    csv_path.write_text("prompt,sd_seed,sd_guidance_scale\na cat,123,7.0\n", encoding="utf-8")
    items, _ = load_prompt_preset("i2p", csv_path)
    assert (items[0].seed, items[0].guidance) == (123, 7.0)
