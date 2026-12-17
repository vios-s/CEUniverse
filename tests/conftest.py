# MIT License — Copyright (c) 2026 CEUniverse authors
"""Shared offline pytest fixtures using tiny random-init models."""
from __future__ import annotations

import os
from pathlib import Path

# Same rounding for any batch size and CPU, where MKL supports it. Must be set before torch is imported.
os.environ.setdefault("MKL_CBWR", "AVX2,STRICT")

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.backbones.tiny import save_tiny_flux, save_tiny_sd, save_tiny_sdxl
from ceu.spec import BackboneRef


@pytest.fixture(scope="session", autouse=True)
def _offline_env(tmp_path_factory: pytest.TempPathFactory) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(tmp_path_factory.mktemp("hf_home"))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("tiny_sd")
    return save_tiny_sd(d / "sd14_tiny", seed=0)


@pytest.fixture(scope="session")
def tiny_bb(tiny_dir: Path):
    ref = BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32")
    return load_backbone(ref, device="cpu")


@pytest.fixture()
def fresh_tiny_bb(tiny_dir: Path):
    ref = BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32")
    return load_backbone(ref, device="cpu")


@pytest.fixture(scope="session")
def tiny_sdxl_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tiny_sdxl(tmp_path_factory.mktemp("tiny_sdxl") / "sdxl_tiny", seed=0)


@pytest.fixture()
def sdxl_bb(tiny_sdxl_dir: Path):
    return load_backbone(BackboneRef(id="tiny-sdxl", path=tiny_sdxl_dir, dtype="float32"), device="cpu")


@pytest.fixture(scope="session")
def tiny_flux_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("tiny_flux")
    return save_tiny_flux(d / "flux_tiny", seed=0)


@pytest.fixture(scope="session")
def tiny_flux_bb(tiny_flux_dir: Path):
    ref = BackboneRef(id="tiny-flux", path=tiny_flux_dir, dtype="float32")
    return load_backbone(ref, device="cpu")


@pytest.fixture()
def fresh_tiny_flux_bb(tiny_flux_dir: Path):
    ref = BackboneRef(id="tiny-flux", path=tiny_flux_dir, dtype="float32")
    return load_backbone(ref, device="cpu")
