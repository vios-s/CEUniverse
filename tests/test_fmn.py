# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for FMN: attention capture loss & gradient parity and Runner execution."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.methods import fmn
from ceu.ops.attention import capture_differentiable_attention
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference.fmn_reference import RefAttnController, RefCrossAttnProcessor


def test_fmn_attention_loss_and_grad_parity(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)

    prompt = "a photo of a cat"
    mask = fmn.find_concept_token_mask(bb_c.tokenizer, prompt, "cat")
    assert mask.shape[0] == 1 and int(mask.sum().item()) >= 1
    emb = bb_c.encode([prompt]).tokens

    x = torch.randn(1, 4, 8, 8)
    t = torch.tensor([300])

    # CEUniverse path
    with capture_differentiable_attention(bb_c.unet, cross_only=True) as captured:
        _ = bb_c.unet(x, t, encoder_hidden_states=emb).sample
        loss_c = fmn.compute_fmn_attention_loss(captured, mask)
    loss_c.backward()

    # Reference path
    ctrl = RefAttnController()
    for name, mod in bb_r.unet.named_modules():
        if name.endswith("attn2") and hasattr(mod, "set_processor"):
            mod.set_processor(RefCrossAttnProcessor(ctrl))
    ctrl.set_concept_positions(mask)
    _ = bb_r.unet(x, t, encoder_hidden_states=emb).sample
    loss_r = ctrl.loss()
    loss_r.backward()

    assert abs(loss_c.item() - loss_r.item()) < 1e-6
    for (nc, pc), (nr, pr) in zip(bb_c.unet.named_parameters(), bb_r.unet.named_parameters()):
        assert nc == nr
        assert (pc.grad is None) == (pr.grad is None)
        if "attn2" in nc and ("to_q" in nc or "to_k" in nc):
            assert pc.grad is not None and pr.grad is not None
        if pc.grad is not None and pr.grad is not None:
            assert torch.allclose(pc.grad, pr.grad, atol=1e-6)


def test_fmn_runner_with_and_without_ti(tiny_dir: Path, tmp_path: Path) -> None:
    for idx, use_ti in enumerate((False, True)):
        out_dir = tmp_path / f"run_fmn_{idx}"
        spec = RunSpec.model_validate(
            {
                "method": "fmn",
                "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
                "erase": ["cat"],
                "seed": 21 + idx,
                "device": "cpu",
                "out_dir": str(out_dir),
                "hparams": {
                    "only_optimize_ca": True,
                    "attn_steps": 3,
                    "use_ti": use_ti,
                    "ti_steps": 2,
                    "n_ti_tokens": 2,
                    "exemplar_ddim_steps": 2,
                    "num_images": 2,
                },
            }
        )
        done = run_spec(spec)
        loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
        assert done.status == "ok" and loaded.status == "ok"
        assert (out_dir / "edited.safetensors").exists()
        assert done.metrics["max_frozen_abs_diff"] == 0.0
        assert done.metrics["n_changed"] > 0
