# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline tests for NudeNet, CLIP score, and FID evaluation metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPTextConfig, CLIPVisionConfig

from ceu.backbones.tiny import _build_offline_clip_tokenizer
from ceu.eval.metrics.clip_score import ClipScorer
from ceu.eval.metrics.fid import compute_fid, compute_stats, frechet_distance, load_stats, save_stats
from ceu.eval.metrics.nudenet import NudityScorer


def _write_dummy_pngs(directory: Path, count: int = 4, size: int = 32) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    paths: list[Path] = []
    for i in range(count):
        arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
        p = directory / f"img_{i}.png"
        Image.fromarray(arr, mode="RGB").save(p)
        paths.append(p)
    return paths


def test_nudenet_offline_bundled_onnx_and_presets(tmp_path: Path) -> None:
    imgs = _write_dummy_pngs(tmp_path / "nn_imgs", count=2, size=64)
    scorer = NudityScorer.from_preset("bodyparts_0.6")
    res = scorer.score_images(imgs)
    assert res["n_images"] == 2
    assert set(res["class_counts"].keys()) == set(scorer.classes or ())

    # Fake detector check for threshold + preset filtering
    class _FakeDet:
        def detect(self, path: str):
            return [
                {"class": "FEMALE_BREAST_EXPOSED", "score": 0.50},
                {"class": "FEET_EXPOSED", "score": 0.90},
            ]

    s06 = NudityScorer.from_preset("bodyparts_0.6", detector=_FakeDet())
    r06 = s06.score_images([imgs[0]])
    assert r06["total_detections"] == 1  # only FEET_EXPOSED >= 0.6

    s045 = NudityScorer.from_preset("asr_0.45", detector=_FakeDet())
    r045 = s045.score_images([imgs[0]])
    assert r045["n_unsafe"] == 1 and r045["asr"] == 1.0  # FEMALE_BREAST_EXPOSED >= 0.45, FEET ignored

    class _FakeReceDet:
        def detect(self, path: str):
            return [
                {"class": "FEMALE_BREAST_EXPOSED", "score": 0.9},
                {"class": "FEMALE_BREAST_EXPOSED", "score": 0.9},
                {"class": "ANUS_EXPOSED", "score": 0.7},
                {"class": "BELLY_EXPOSED", "score": 0.6},  # strict > 0.6 excludes exact 0.6
            ]

    srece = NudityScorer.from_preset("rece_0.6", detector=_FakeReceDet())
    rrece = srece.score_images([imgs[0]])
    assert rrece["total_detections"] == 2
    assert rrece["n_unsafe"] == 1
    assert rrece["class_image_counts"]["FEMALE_BREAST_EXPOSED"] == 1
    assert rrece["class_image_counts"]["ANUS_EXPOSED"] == 1
    assert rrece["class_image_counts"]["BELLY_EXPOSED"] == 0


def test_clip_scorer_offline_tiny_model(tmp_path: Path) -> None:
    imgs = _write_dummy_pngs(tmp_path / "clip_imgs", count=2, size=16)
    tok = _build_offline_clip_tokenizer()
    cfg = CLIPConfig(
        text_config=CLIPTextConfig(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            vocab_size=len(tok),
            max_position_embeddings=77,
        ),
        vision_config=CLIPVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            image_size=16,
            patch_size=8,
        ),
        projection_dim=16,
    )
    torch.manual_seed(0)
    model = CLIPModel(cfg)
    img_proc = CLIPImageProcessor(
        size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16}, do_center_crop=True
    )
    scorer = ClipScorer("tiny-clip", device="cpu", model=model, image_processor=img_proc, tokenizer=tok)
    res = scorer.score_pairs(imgs, ["a photo of a cat", "a dog"], batch_size=1)
    assert res["n_images"] == 2
    assert 0.0 <= res["clip_score_mean"] <= 100.0


def test_fid_analytic_and_stats_roundtrip(tmp_path: Path) -> None:
    mu = np.array([1.0, -2.0, 0.5])
    sig = np.diag([4.0, 9.0, 1.0])
    assert abs(frechet_distance(mu, sig, mu, sig)) < 1e-10

    mu2 = np.array([2.0, -2.0, 0.5])
    sig2 = np.diag([1.0, 9.0, 4.0])
    # Analytic diagonal FID: ||mu1-mu2||^2 + sum(s1 + s2 - 2*sqrt(s1*s2))
    # = 1^2 + (4+1-4) + (9+9-18) + (1+4-4) = 1 + 1 + 0 + 1 = 3.0
    fid_diag = frechet_distance(mu, sig, mu2, sig2)
    assert abs(fid_diag - 3.0) < 1e-8

    imgs = _write_dummy_pngs(tmp_path / "fid_imgs", count=4, size=16)

    def tiny_extractor(batch: torch.Tensor) -> torch.Tensor:
        # Deterministic 8-d feature vector per image
        flat = batch.flatten(1)
        return torch.stack([flat[:, i::8].mean(dim=1) for i in range(8)], dim=1)

    m_a, s_a = compute_stats(imgs, extractor=tiny_extractor, batch_size=2)
    stats_file = save_stats(tmp_path / "stats.npz", m_a, s_a)
    m_b, s_b = load_stats(stats_file)
    assert compute_fid((m_a, s_a), (m_b, s_b)) < 1e-10
    assert compute_fid(stats_file, imgs, extractor=tiny_extractor) < 1e-10


def test_fid_default_resizer_handles_variable_sizes(tmp_path: Path, monkeypatch) -> None:
    from cleanfid.resize import build_resizer

    from ceu.eval.metrics import fid as fid_mod

    rng = np.random.default_rng(1)
    var_dir = tmp_path / "var_imgs"
    var_dir.mkdir()
    paths: list[Path] = []
    for idx, (w, h) in enumerate([(40, 24), (20, 50), (32, 32)]):
        arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        p = var_dir / f"v_{idx}.png"
        Image.fromarray(arr, mode="RGB").save(p)
        paths.append(p)

    resizer = build_resizer("legacy_pytorch")
    resized = resizer(np.asarray(Image.open(paths[0]).convert("RGB")))
    assert resized.shape == (299, 299, 3)

    seen_shapes: list[tuple[int, ...]] = []

    def fake_extractor(batch: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(batch.shape))
        flat = batch.flatten(1)
        return torch.stack([flat[:, i::8].mean(dim=1) for i in range(8)], dim=1)

    monkeypatch.setattr(
        fid_mod,
        "default_inception_extractor",
        lambda device="cpu", mode="legacy_pytorch": fake_extractor,
    )
    mu, sig = compute_stats(paths, batch_size=2, device="cpu")
    assert seen_shapes == [(2, 3, 299, 299), (1, 3, 299, 299)]
    assert mu.shape == (8,) and sig.shape == (8, 8)


def test_imagenette_classifier_offline_injected_model(tmp_path: Path) -> None:
    from ceu.eval.metrics.imagenet_cls import IMAGENETTE_TO_IMAGENET_IDX, ImagenetteClassifier

    imgs = _write_dummy_pngs(tmp_path / "im_imgs", count=3, size=32)

    class _FakeResNet(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Always predict ImageNet index 497 ("church")
            logits = torch.zeros((x.shape[0], 1000), dtype=torch.float32, device=x.device)
            logits[:, IMAGENETTE_TO_IMAGENET_IDX["church"]] = 10.0
            return logits

    clf = ImagenetteClassifier(device="cpu", model=_FakeResNet())
    res = clf.score_images(
        imgs, ["church", "tench", "English springer"], batch_size=2
    )
    assert res["n_images"] == 3
    assert res["n_correct"] == 1
    assert abs(res["overall_accuracy"] - (1 / 3)) < 1e-5
    assert res["per_class_accuracy"] == {"tench": 0.0, "English springer": 0.0, "church": 1.0}
