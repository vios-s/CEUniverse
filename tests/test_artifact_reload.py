# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests verifying unified artifact reload across delta, hook_config, and gated_lora methods."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ceu.eval.generate import load_eval_backbone
from ceu.runner import run as run_spec
from ceu.spec import RunSpec

_CASES: list[tuple[str, dict[str, Any]]] = [
    ("uce", {"erase": ["cat"], "preserve": ["dog", "tree"]}),
    (
        "adavd",
        {
            "erase": ["cat", "dog"],
            "hparams": {"atten_type": "retain", "record_type": "values", "total_timesteps": 4},
        },
    ),
    (
        "safree",
        {
            "erase": ["cat"],
            "hparams": {"alpha": 0.01, "enable_fft_reattn": True},
        },
    ),
    (
        "mce",
        {
            "erase": ["cat"],
            "preserve": ["dog", "tree"],
            "hparams": {"steps": 3, "ddim_steps": 4, "binarize": True, "keep_ratio": 0.5},
        },
    ),
    (
        "concept_steerers",
        {
            "erase": ["cat"],
            "anchor": "dog",
            "hparams": {
                "expansion_factor": 4,
                "k_sparse": 8,
                "steer_top_k": 4,
                "steer_lambda": 1.5,
                "train_steps": 10,
            },
        },
    ),
    (
        "tokenerase",
        {
            "erase": ["cat"],
            "anchor": "dog",
            "hparams": {"iterations": 3, "ddim_steps": 4, "enable_mrsa": True},
        },
    ),
    (
        "sld",
        {
            "erase": ["cat"],
            "hparams": {
                "preset": "custom",
                "sld_guidance_scale": 1000.0,
                "sld_warmup_steps": 0,
                "sld_threshold": 1.0,
            },
        },
    ),
    (
        "trasce",
        {
            "erase": ["cat"],
            "hparams": {"guidance_loss_scale": 25.0, "discrepancy_scale": 5.0, "sigma": 2.0},
        },
    ),
    (
        "semantic_surgery",
        {
            "erase": ["cat"],
            "anchor": "dog",
            "hparams": {"beta": 0.5, "gamma": 0.5, "alpha_threshold": 0.0, "lambda_weight": 1.0},
        },
    ),
    (
        "cpe",
        {
            "erase": ["cat"],
            "preserve": ["dog", "tree", "house", "car"],
            "hparams": {
                "rank": 1,
                "gate_rank": 4,
                "num_stages": 2,
                "iterations": 3,
                "factor_init_iter": 1,
                "lr_warmup_steps": 0,
                "adv_iters": 2,
                "num_add_prompts": 2,
                "sampling_batch_size": 2,
                "max_anchor_pool": 4,
            },
        },
    ),
    (
        "gloce",
        {
            "erase": ["cat"],
            "preserve": ["dog", "tree", "house"],
            "hparams": {
                "scope": "unet_ca_v",
                "gate_rank": 1,
                "update_rank": 2,
                "degen_rank": 2,
                "rollout_steps": 3,
                "start_timestep": 0,
                "end_timestep": 2,
                "max_anchors": 3,
            },
        },
    ),
    (
        "receler",
        {
            "erase": ["cat"],
            "hparams": {
                "rank": 8,
                "iterations": 3,
                "advrs_iters": 2,
                "ddim_steps": 4,
            },
        },
    ),
]


@pytest.mark.parametrize("method_id,extra", _CASES, ids=[c[0] for c in _CASES])
def test_load_eval_backbone_reloads_all_artifact_formats(
    tiny_bb,
    tiny_dir: Path,
    tmp_path: Path,
    method_id: str,
    extra: dict[str, Any],
) -> None:
    out_dir = tmp_path / f"artifact_{method_id}"
    spec = RunSpec.model_validate(
        {
            "method": method_id,
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "seed": 17,
            "device": "cpu",
            "out_dir": str(out_dir),
            **extra,
        }
    )
    done = run_spec(spec)
    assert done.status == "ok"

    reloaded_a = load_eval_backbone(tiny_dir, delta_dir=out_dir, dtype="float32", device="cpu")
    reloaded_b = load_eval_backbone(tiny_dir, delta_dir=out_dir, dtype="float32", device="cpu")

    # Compare both float UNet/TE forward pass (exact, avoids uint8 quantization rounding)
    # and deterministic end-to-end sampling.
    probe = "a cat"
    gen = torch.Generator("cpu").manual_seed(7)
    in_ch = int(getattr(tiny_bb.unet.config, "in_channels", 4))
    sz = int(getattr(tiny_bb.unet.config, "sample_size", 8))
    x = torch.randn((1, in_ch, sz, sz), generator=gen, dtype=torch.float32)
    t = torch.tensor([500], dtype=torch.long)

    base_out = tiny_bb.predict_cfg(x, t, tiny_bb.encode([probe]), tiny_bb.encode([""]), 7.5)
    out_a = reloaded_a.predict_cfg(x, t, reloaded_a.encode([probe]), reloaded_a.encode([""]), 7.5)
    out_b = reloaded_b.predict_cfg(x, t, reloaded_b.encode([probe]), reloaded_b.encode([""]), 7.5)
    assert torch.allclose(out_a, out_b, atol=1e-6), f"{method_id} float reload not deterministic"
    float_diff = float((out_a - base_out).abs().max().item())
    assert float_diff > 1e-7, f"{method_id} reloaded artifact had zero effect on predict_cfg ({float_diff})"

    imgs_a = reloaded_a.sample([probe], [7], steps=3, guidance_scale=7.5, size=64)
    imgs_b = reloaded_b.sample([probe], [7], steps=3, guidance_scale=7.5, size=64)
    arr_a = np.asarray(imgs_a[0], dtype=np.float32)
    arr_b = np.asarray(imgs_b[0], dtype=np.float32)
    assert arr_a.shape == (64, 64, 3)
    assert np.allclose(arr_a, arr_b, atol=1e-4), f"{method_id} sample reload not deterministic"
