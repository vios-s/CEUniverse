# MIT License — Copyright (c) 2026 CEUniverse authors
"""Some methods can load the authors' released component instead of training."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from ceu.backbones.base import load_backbone
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec


@pytest.mark.parametrize(("method", "part"), [("safetydpo", "unet"), ("safe_clip", "text_encoder")])
def test_released_component_is_loaded_and_reloads(method: str, part: str, tiny_dir: Path, tmp_path: Path) -> None:
    ref = BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32")
    released = getattr(load_backbone(ref, device="cpu"), part)
    with torch.no_grad():
        for p in released.parameters():
            p.mul_(0.9)
    src = tmp_path / "released"
    released.save_pretrained(src / "unet" if part == "unet" else src)

    def _spec(path: Path, out: str) -> RunSpec:
        return RunSpec.model_validate(
            {
                "method": method,
                "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
                "erase": ["nudity"],
                "device": "cpu",
                "seed": 0,
                "out_dir": str(tmp_path / out),
                "hparams": {"pretrained_path": str(path)},
            }
        )

    run_spec(_spec(src, "run"))
    bb = load_backbone(ref, device="cpu")
    bb.load_delta(tmp_path / "run", strict_base=True)
    for got, want in zip(getattr(bb, part).parameters(), released.parameters(), strict=True):
        assert torch.equal(got, want)

    base = tiny_dir if part == "unet" else tiny_dir / "text_encoder"
    with pytest.raises(ValueError, match="identical to the base"):
        run_spec(_spec(base, "same"))


@pytest.mark.parametrize(
    ("method", "part"),
    [("stereo", "unet"), ("sage", "text_encoder"), ("advunlearn", "text_encoder"), ("ant", "unet"), ("trce_stage2", "unet")],
)
def test_released_state_dict_file_is_loaded(method: str, part: str, tiny_dir: Path, tmp_path: Path) -> None:
    ref = BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32")
    released = getattr(load_backbone(ref, device="cpu"), part)
    with torch.no_grad():
        for p in released.parameters():
            p.mul_(0.9)
    state = released.state_dict()
    if method == "sage":  # the authors' file holds a wrapper with extra keys and the transformers 4 names
        state = {f"text_encoder.text_model.{k.removeprefix('text_model.')}": v for k, v in state.items()}
        state["embedding.token_embedding.weight"] = torch.zeros(1)
    weights = tmp_path / ("w.safetensors" if method == "trce_stage2" else "w.pt")
    if method == "trce_stage2":
        save_file(state, weights)
    else:
        torch.save(state, weights)
    spec = RunSpec.model_validate(
        {
            "method": method,
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["nudity"],
            "device": "cpu",
            "seed": 0,
            "out_dir": str(tmp_path / "run"),
            "hparams": {"pretrained_path": str(weights)},
        }
    )
    run_spec(spec)
    bb = load_backbone(ref, device="cpu")
    bb.load_delta(tmp_path / "run", strict_base=True)
    for got, want in zip(getattr(bb, part).parameters(), released.parameters(), strict=True):
        assert torch.equal(got, want)


def test_released_flux_lora_is_loaded(tiny_flux_dir: Path, tmp_path: Path) -> None:
    ref = BackboneRef(id="tiny-flux", path=tiny_flux_dir, dtype="float32")
    name = "transformer_blocks.0.attn.add_k_proj"
    w = load_backbone(ref, device="cpu").transformer.get_submodule(name).weight.detach().clone()
    down, up = torch.randn(2, w.shape[1]), torch.randn(w.shape[0], 2)
    src = tmp_path / "lora.safetensors"
    save_file({f"transformer.{name}.lora_A.weight": down, f"transformer.{name}.lora_B.weight": up}, src)
    out = tmp_path / "run"
    run_spec(
        RunSpec.model_validate(
            {
                "method": "eraseanything",
                "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
                "erase": ["nudity"],
                "device": "cpu",
                "seed": 0,
                "out_dir": str(out),
                "hparams": {"pretrained_path": str(src)},
            }
        )
    )
    assert len(load_file(out / "lora_adapter" / "adapter_model.safetensors")) == 2
    bb = load_backbone(ref, device="cpu")
    bb.load_delta(out, strict_base=True)
    assert torch.allclose(bb.transformer.get_submodule(name).weight, w + up @ down, atol=1e-5)
