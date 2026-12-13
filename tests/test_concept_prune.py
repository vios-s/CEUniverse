# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for ConceptPrune: Wanda skill-mask parity, zeroing invariant, and Runner delta export."""
from __future__ import annotations

from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import concept_prune
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.concept_prune_reference import reference_wanda_prune_mask


def test_concept_prune_wanda_mask_parity() -> None:
    torch.manual_seed(14)
    w = torch.randn(16, 32)
    t_norms = [torch.rand(32) * (1.0 + 0.2 * i) for i in range(6)]
    b_norms = [torch.rand(32) for _ in range(6)]

    m_c = concept_prune.compute_wanda_prune_mask(w, t_norms, b_norms, skill_ratio=0.1, select_steps=3)
    m_r = reference_wanda_prune_mask(w, t_norms, b_norms, skill_ratio=0.1, select_steps=3)
    assert torch.equal(m_c, m_r)
    assert m_c.any()


def test_concept_prune_runner_and_delta(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_concept_prune"
    spec = RunSpec.model_validate(
        {
            "method": "concept_prune",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "preserve": ["a scenic mountain"],
            "seed": 17,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": {"num_timesteps": 4, "skill_ratio": 0.05, "select_steps": 2, "seed_samples": 1},
        }
    )
    done = run_spec(spec)
    loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
    assert done.status == "ok" and loaded.status == "ok"
    assert (out_dir / "edited.safetensors").is_file()
    assert done.metrics["pruned_weights"] > 0

    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    base_zeros = sum(int((p == 0).sum().item()) for p in base_bb.unet.parameters())
    base_bb.load_delta(out_dir, strict_base=True)
    after_zeros = sum(int((p == 0).sum().item()) for p in base_bb.unet.parameters())
    assert after_zeros > base_zeros
