# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for AdvUnlearn: soft-prompt attack, text-encoder parity, frozen UNet/embeddings, and Runner."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from ceu.backbones.base import load_backbone
from ceu.methods import advunlearn
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.advunlearn_reference import reference_advunlearn_outer_step


def test_advunlearn_outer_step_parity_vs_reference(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)
    orig_te = copy.deepcopy(bb_c.text_encoder).eval().requires_grad_(False)
    orig_unet = copy.deepcopy(bb_c.unet).eval().requires_grad_(False)

    keys_c, p_c = advunlearn.select_advunlearn_parameters(bb_c)
    keys_r, p_r = advunlearn.select_advunlearn_parameters(bb_r)
    assert keys_c == keys_r
    assert all("token_embedding" not in k and "position_embedding" not in k for k in keys_c)
    assert all(k.startswith("text_encoder.") for k in keys_c)

    bb_c.text_encoder.train()
    bb_r.text_encoder.train()
    # SGD, not Adam: Adam turns rounding in near-zero gradients, which depends on the CPU, into full-size steps.
    before = [p.detach().clone() for p in p_c]
    opt_c = torch.optim.SGD(p_c, lr=1e-2)
    opt_r = torch.optim.SGD(p_r, lr=1e-2)
    sched = make_esd_ddim_scheduler(bb_c.scheduler.config, 6, "cpu")

    w_ids = bb_c.tokenizer(["nudity"], padding="max_length", max_length=77, return_tensors="pt").input_ids
    r_ids = bb_c.tokenizer(["a photo of a cat"], padding="max_length", max_length=77, return_tensors="pt").input_ids
    emb_0 = orig_te(bb_c.tokenizer([""], padding="max_length", max_length=77, return_tensors="pt").input_ids)[0]
    emb_p = orig_te(w_ids)[0]

    for step in range(2):
        z_t = torch.randn(1, 4, 8, 8)
        rz_t = torch.randn(1, 4, 8, 8)
        ts = torch.tensor([400 + 100 * step], dtype=torch.long)

        l_c, _, _ = advunlearn.advunlearn_outer_step(
            bb_c,
            orig_unet,
            orig_te,
            sched,
            emb_0=emb_0,
            emb_p=emb_p,
            latents_z_T=z_t,
            stop_index=1,
            target_tokens_fn=lambda: bb_c.encode(["nudity"], grad=True).tokens,
            retain_prompts=["a photo of a cat"],
            retain_z_T=rz_t,
            precomputed_timestep=ts,
        )
        l_r = reference_advunlearn_outer_step(
            bb_r.unet,
            orig_unet,
            bb_r.text_encoder,
            orig_te,
            sched,
            emb_0=emb_0,
            emb_p=emb_p,
            latents_z_T=z_t,
            stop_index=1,
            t_ddpm=ts,
            word_input_ids=w_ids,
            retain_input_ids=r_ids,
            retain_z_T=rz_t,
        )
        assert float(l_c.item()) == pytest.approx(float(l_r.item()), rel=1e-5, abs=1e-6)
        opt_c.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)
        l_c.backward()
        l_r.backward()
        opt_c.step()
        opt_r.step()

    def norm(xs, ys):
        return sum(float((x.detach() - y.detach()).double().square().sum()) for x, y in zip(xs, ys)) ** 0.5

    assert norm(p_c, p_r) < 1e-3 * norm(p_c, before)


def test_advunlearn_attack_types_and_runner_delta_roundtrip(tiny_dir: Path, tmp_path: Path) -> None:
    for atype, method in (("prefix_k", "pgd"), ("add", "fast_at"), ("suffix_k", "pgd"), ("replace_k", "pgd")):
        out = tmp_path / f"adv_{atype}"
        spec = RunSpec.model_validate(
            {
                "method": "advunlearn",
                "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
                "erase": ["nudity"],
                "anchor": "person",
                "preserve": ["a photo of a cat", "a calm landscape"],
                "hparams": {
                    "iterations": 3,
                    "warmup_iter": 1,
                    "prompt_update_step": 1,
                    "attack_steps": 2,
                    "attack_type": atype,
                    "attack_method": method,
                    "adv_prompt_num": 2,
                    "ddim_steps": 4,
                    "retain_mode": "reg",
                    "retain_batch": 1,
                    "lr": 1e-3,
                },
                "seed": 17,
                "device": "cpu",
                "out_dir": str(out),
            }
        )
        done = run_spec(spec)
        loaded = Done.model_validate_json((out / "DONE.json").read_text())
        assert loaded.status == "ok"
        assert done.metrics["max_frozen_abs_diff"] == 0.0
        assert done.metrics["n_changed"] > 0

    # Verify load_delta restores text_encoder edits while keeping UNet and embeddings frozen
    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edit_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edit_bb.load_delta(tmp_path / "adv_prefix_k")

    for k, p_base in base_bb.parameters("all").items():
        assert torch.equal(p_base, edit_bb.parameters("all")[k])
    emb_keys = [k for k in base_bb.parameters("text_encoder") if "embedding" in k]
    assert len(emb_keys) > 0
    for ek in emb_keys:
        assert torch.equal(
            base_bb.parameters("text_encoder")[ek],
            edit_bb.parameters("text_encoder")[ek],
        )
