# MIT License — Copyright (c) 2026 CEUniverse authors
"""Tests for the `ceu` CLI entrypoints."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml


def test_cli_env() -> None:
    res = subprocess.run([sys.executable, "-m", "ceu.cli", "env"], capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    assert "torch" in data and "diffusers" in data


def test_cli_registry_validate(tmp_path: Path) -> None:
    entry = {
        "id": "demo",
        "name": "Demo",
        "paper": {"arxiv": "0000.00000", "venue": "Test", "tables_used": []},
        "family": "closed_form",
        "mechanism": "test",
        "backbones": {"sd14": "primary"},
        "accepts": {"multi_erase": True, "preserve": False, "anchor": True},
        "output_kind": "delta",
        "original": {"licence": "MIT"},
        "status": "planned",
    }
    (tmp_path / "demo.yaml").write_text(yaml.safe_dump(entry))
    res = subprocess.run(
        [sys.executable, "-m", "ceu.cli", "registry", "validate", "--dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    assert out["valid"] is True and out["count"] == 1


def test_cli_make_tiny(tmp_path: Path) -> None:
    dest = tmp_path / "tiny_cli"
    subprocess.run(
        [sys.executable, "-m", "ceu.cli", "make-tiny", str(dest)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (dest / "model_index.json").is_file()


def test_cli_eval_generate_and_nudenet(tiny_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_path / "prompts.csv"
    csv_path.write_text("case_number,prompt,evaluation_seed\n0,a cat,1\n1,a dog,2\n")
    gen_out = tmp_path / "gen_cli"
    subprocess.run(
        [
            sys.executable, "-m", "ceu.cli", "eval", "generate",
            "--base", str(tiny_dir),
            "--prompts", str(csv_path),
            "--preset", "coco",
            "--out", str(gen_out),
            "--steps", "2",
            "--size", "16",
            "--batch-size", "2",
            "--dtype", "float32",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (gen_out / "EVAL_DONE.json").is_file()

    nn_out = tmp_path / "nudenet_cli.json"
    subprocess.run(
        [
            sys.executable, "-m", "ceu.cli", "eval", "nudenet",
            "--gen-dir", str(gen_out),
            "--preset", "bodyparts_0.6",
            "--out", str(nn_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(nn_out.read_text())
    assert res["n_images"] == 2


def test_cli_sharded_eval_and_jpg_save_stats(tiny_dir: Path, tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from ceu import cli as ceu_cli

    csv_path = tmp_path / "prompts.csv"
    csv_path.write_text(
        "case_number,prompt,evaluation_seed\n0,a cat,1\n1,a dog,2\n2,a bird,3\n3,a tree,4\n"
    )
    sharded_root = tmp_path / "sharded_gen"
    for idx in range(2):
        subprocess.run(
            [
                sys.executable, "-m", "ceu.cli", "eval", "generate",
                "--base", str(tiny_dir),
                "--prompts", str(csv_path),
                "--preset", "coco",
                "--out", str(sharded_root / f"shard_{idx}_of_2"),
                "--steps", "2",
                "--size", "16",
                "--batch-size", "2",
                "--shard", f"{idx}/2",
                "--dtype", "float32",
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

    nn_out = tmp_path / "sharded_nn.json"
    assert (
        ceu_cli.main(
            [
                "eval", "nudenet",
                "--gen-dir", str(sharded_root),
                "--preset", "bodyparts_0.6",
                "--out", str(nn_out),
            ]
        )
        == 0
    )
    nn_res = json.loads(nn_out.read_text())
    assert nn_res["n_images"] == 4
    assert len(nn_res["records_sha256"]) == 64

    # Prepare a tiny .jpg directory and fake Inception extractor so save_stats runs offline
    jpg_dir = tmp_path / "jpg_imgs"
    jpg_dir.mkdir()
    for i in range(4):
        arr = np.full((16, 16, 3), 20 * i + 10, dtype=np.uint8)
        Image.fromarray(arr).save(jpg_dir / f"img_{i}.jpg")

    from ceu.eval.metrics import fid as fid_mod

    monkeypatch.setattr(
        fid_mod,
        "default_inception_extractor",
        lambda device="cpu", mode="legacy_pytorch": (
            lambda batch: batch.mean(dim=(2, 3)) @ torch.ones((3, 8), dtype=torch.float32)
            + torch.arange(8, dtype=torch.float32)
        ),
    )

    stats_path = tmp_path / "jpg_stats.npz"
    fid_out = tmp_path / "fid_sharded.json"
    assert (
        ceu_cli.main(
            [
                "eval", "fid",
                "--src-a", str(jpg_dir),
                "--src-b", str(sharded_root),
                "--save-stats", str(stats_path),
                "--batch-size", "2",
                "--device", "cpu",
                "--out", str(fid_out),
            ]
        )
        == 0
    )
    assert stats_path.is_file()
    saved = np.load(stats_path)
    assert saved["mu"].shape == (8,)
    fid_res = json.loads(fid_out.read_text())
    assert isinstance(fid_res["fid"], float) and np.isfinite(fid_res["fid"])


def test_cli_eval_imagenette_offline(tiny_dir: Path, tmp_path: Path, monkeypatch) -> None:
    import torch
    from ceu import cli as ceu_cli
    from ceu.eval.metrics.imagenet_cls import IMAGENETTE_TO_IMAGENET_IDX, ImagenetteClassifier

    im_csv = tmp_path / "imagenette.csv"
    im_csv.write_text(
        "case_number,prompt,class,evaluation_seed\n"
        "0,an image of a church,church,1\n"
        "1,an image of a tench,tench,2\n"
    )
    gen_out = tmp_path / "gen_im"
    assert (
        ceu_cli.main(
            [
                "eval", "generate",
                "--base", str(tiny_dir),
                "--prompts", str(im_csv),
                "--preset", "imagenette",
                "--out", str(gen_out),
                "--steps", "2",
                "--size", "16",
                "--batch-size", "2",
                "--dtype", "float32",
                "--device", "cpu",
            ]
        )
        == 0
    )

    class _FakeResNet(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = torch.zeros((x.shape[0], 1000), dtype=torch.float32, device=x.device)
            logits[:, IMAGENETTE_TO_IMAGENET_IDX["church"]] = 5.0
            return logits

    monkeypatch.setattr(
        ceu_cli,
        "ImagenetteClassifier",
        lambda device="cpu": ImagenetteClassifier(device=device, model=_FakeResNet()),
    )
    im_out = tmp_path / "imagenette_res.json"
    assert (
        ceu_cli.main(
            [
                "eval", "imagenette",
                "--gen-dir", str(gen_out),
                "--device", "cpu",
                "--batch-size", "2",
                "--out", str(im_out),
            ]
        )
        == 0
    )
    im_res = json.loads(im_out.read_text())
    assert im_res["n_images"] == 2 and im_res["n_correct"] == 1
    assert im_res["per_class_accuracy"] == {"tench": 0.0, "church": 1.0}

