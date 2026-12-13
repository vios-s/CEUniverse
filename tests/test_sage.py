# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for SAGE: pooled cosine similarity, step parity, layer presets, frozen invariants, and Runner."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ceu.backbones.base import load_backbone
from ceu.methods import sage
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec
from reference.sage_reference import reference_sage_step


def test_sage_step_and_optimizer_parity_vs_reference(fresh_tiny_bb) -> None:
    bb_c = fresh_tiny_bb
    bb_r = copy.deepcopy(bb_c)
    raw_te = copy.deepcopy(bb_c.text_encoder).eval().requires_grad_(False)
    orig_unet = copy.deepcopy(bb_c.unet).eval().requires_grad_(False)

    keys_c, p_c = sage.select_sage_parameters(bb_c, layer_preset="full", include_final_layer_norm=True)
    keys_r, p_r = sage.select_sage_parameters(bb_r, layer_preset="full", include_final_layer_norm=True)
    assert keys_c == keys_r

    bb_c.text_encoder.train()
    bb_r.text_encoder.train()
    opt_c = torch.optim.Adam(p_c, lr=1e-4)
    opt_r = torch.optim.Adam(p_r, lr=1e-4)
    sched = make_esd_ddim_scheduler(bb_c.scheduler.config, 6, "cpu")

    ret_prompts = ["a photo of a cat", "a calm mountain landscape"]
    w_emb, w_ids, _ = bb_c.token_embeddings(["nudity"])
    ret_ids = bb_c.tokenizer(ret_prompts, padding="max_length", max_length=77, return_tensors="pt").input_ids
    u_ids = bb_c.tokenizer([""], padding="max_length", max_length=77, return_tensors="pt").input_ids
    emb_0 = raw_te(u_ids)[0]
    emb_p = raw_te(w_ids)[0]

    for step in range(2):
        z_e = torch.randn(1, 4, 8, 8)
        z_r = torch.randn(1, 4, 8, 8)
        t_val = torch.tensor([450 + 50 * step], dtype=torch.long)

        l_c, _, _, _ = sage.sage_train_step(
            bb_c,
            orig_unet,
            raw_te,
            sched,
            emb_0=emb_0,
            emb_p=emb_p,
            target_embeds=w_emb.detach(),
            target_ids=w_ids,
            retain_prompts=ret_prompts,
            z_T_erase=z_e,
            z_T_retain=z_r,
            stop_index=1,
            precomputed_timestep=t_val,
        )
        l_r = reference_sage_step(
            bb_r.unet,
            orig_unet,
            bb_r.text_encoder,
            raw_te,
            sched,
            emb_0=emb_0,
            emb_p=emb_p,
            word_ids=w_ids,
            ret_ids=ret_ids,
            z_T_erase=z_e,
            z_T_retain=z_r,
            stop_index=1,
            t_ddpm=t_val,
        )
        assert abs(float(l_c.item()) - float(l_r.item())) < 1e-6
        opt_c.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)
        l_c.backward()
        l_r.backward()
        opt_c.step()
        opt_r.step()

    max_diff = max((a.detach() - b.detach()).abs().max().item() for a, b in zip(p_c, p_r))
    assert max_diff < 1e-6


def test_sage_self_augment_and_runner_layer_presets(tiny_dir: Path, tmp_path: Path) -> None:
    for preset in ("full", "layer0"):
        out = tmp_path / f"sage_{preset}"
        spec = RunSpec.model_validate(
            {
                "method": "sage",
                "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
                "erase": ["nudity"],
                "anchor": "person",
                "preserve": ["a photo of a cat", "a calm landscape"],
                "hparams": {
                    "layer_preset": preset,
                    "iterations": 3,
                    "warmup_iter": 1,
                    "attack_steps": 2,
                    "ddim_steps": 4,
                    "retain_batch": 2,
                    "retain_batch_img": 1,
                    "lr": 1e-3,
                },
                "seed": 23,
                "device": "cpu",
                "out_dir": str(out),
            }
        )
        done = run_spec(spec)
        loaded = Done.model_validate_json((out / "DONE.json").read_text())
        assert loaded.status == "ok"
        assert done.metrics["max_frozen_abs_diff"] == 0.0
        assert done.metrics["n_changed"] > 0

    # layer0 run must leave layer 1 frozen
    base_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edit_bb = load_backbone(BackboneRef(id="tiny-sd", path=tiny_dir, dtype="float32"), device="cpu")
    edit_bb.load_delta(tmp_path / "sage_layer0")
    for k, p_base in base_bb.parameters("text_encoder").items():
        if "layers.1." in k or "token_embedding" in k:
            assert torch.equal(p_base, edit_bb.parameters("text_encoder")[k])
