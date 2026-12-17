# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for FluxBackbone and FLUX generalisation wave (UCE, RECE, SPEED, ESD, EraseFlow)."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from ceu.backbones.base import TextCond, load_backbone
from ceu.backbones.flux_mmdit import FluxBackbone
from ceu.methods import eraseflow
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, Done, RunSpec


def test_flux_backbone_contract_and_delta_roundtrip(fresh_tiny_flux_bb: FluxBackbone, tmp_path: Path) -> None:
    bb = fresh_tiny_flux_bb
    assert bb.family == "flux_mmdit"
    assert bb.target_space == "flow"
    assert len(bb.text_encoders()) == 2
    assert len(bb.cross_attn_layers()) == 1

    cond = bb.encode(["cat", "dog"])
    assert cond.tokens.shape == (2, 32, 32)
    assert cond.pooled is not None and cond.pooled.shape == (2, 32)
    assert not torch.allclose(cond.tokens[0], cond.tokens[1])

    embeds, input_ids, mask = bb.token_embeddings(["cat"])
    c_emb = bb.encode_from_embeddings(embeds, input_ids, mask)
    assert c_emb.tokens.shape == (1, 32, 32)

    for role in ("text_kv", "text_attn", "non_text", "all", "text_encoder"):
        assert len(bb.edit_targets(role)) > 0  # type: ignore[arg-type]
        assert len(bb.parameters(role)) > 0  # type: ignore[arg-type]

    shape, img_ids = bb.default_packed_latent_shape(2)
    x = torch.randn(shape)
    cond.extras["img_ids"] = img_ids
    v = bb.predict(x, torch.tensor([1000.0, 500.0]), cond, guidance=3.5)
    assert v.shape == shape and torch.isfinite(v).all()

    noisy = bb.add_noise(x, torch.randn_like(x), torch.tensor([500.0, 250.0]))
    assert noisy.shape == shape

    lat = bb.denoise_to(2, bb.encode(["cat"]), seed=7, n_steps=4)
    assert lat.shape == (1, shape[1], shape[2])

    with bb.capture_attention() as cap:
        single_c = bb.encode(["cat"])
        single_c.extras["img_ids"] = img_ids
        _ = bb.predict(x[:1], torch.tensor([500.0]), single_c)
    assert len(cap) == 1
    probs = next(iter(cap.values()))
    assert probs.shape == (1, shape[1], 32)

    imgs = bb.sample(["cat"], [11], steps=2, size=16)
    assert len(imgs) == 1 and imgs[0].size == (16, 16)

    # Delta roundtrip + strict base hash check
    delta_dir = tmp_path / "flux_delta"
    orig_ctx = bb.transformer.context_embedder.weight.detach().clone()
    with torch.no_grad():
        bb.transformer.context_embedder.weight.add_(0.25)
    bb.save_delta(delta_dir, ["transformer.context_embedder.weight"])
    with torch.no_grad():
        bb.transformer.context_embedder.weight.copy_(orig_ctx)
    bb.load_delta(delta_dir, strict_base=True)
    assert torch.allclose(bb.transformer.context_embedder.weight, orig_ctx + 0.25, atol=1e-6)

    bb._base_hashes["transformer"] = "bad_hash"
    with pytest.raises(ValueError, match="hash mismatch"):
        bb.load_delta(delta_dir, strict_base=True)


def test_flux_closed_form_methods_uce_rece_speed(tiny_flux_dir: Path, tmp_path: Path) -> None:
    for idx, (method, hparams) in enumerate(
        [
            ("uce", {"lamb": 0.5}),
            ("rece", {"epochs": 2, "regular_scale": 0.1, "lamb": 0.1}),
            ("speed", {"aug_num": 2, "threshold": 0.1, "num_null_clusters": 2}),
        ]
    ):
        out_dir = tmp_path / f"run_flux_{method}"
        spec = RunSpec.model_validate(
            {
                "method": method,
                "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
                "erase": ["cat"],
                "anchor": "dog",
                "preserve": ["tree"],
                "seed": 100 + idx,
                "device": "cpu",
                "out_dir": str(out_dir),
                "hparams": hparams,
            }
        )
        done = run_spec(spec)
        loaded = Done.model_validate_json((out_dir / "DONE.json").read_text())
        assert done.status == "ok" and loaded.status == "ok"
        assert (out_dir / "edited.safetensors").is_file()
        assert done.metrics["n_tensors" if method != "speed" else "n_edited_tensors"] > 0

        # Ensure edited delta loads cleanly onto a fresh FluxBackbone
        bb_check = load_backbone(BackboneRef(id="tiny-flux", path=tiny_flux_dir, dtype="float32"), device="cpu")
        bb_check.load_delta(out_dir, strict_base=True)


def test_flux_finetune_methods_esd_and_eraseflow(tiny_flux_dir: Path, tmp_path: Path) -> None:
    # ESD-x and ESD-u on FLUX rectified flow
    for variant in ("esd-x", "esd-u"):
        out_esd = tmp_path / f"run_flux_{variant}"
        spec_esd = RunSpec.model_validate(
            {
                "method": "esd",
                "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
                "erase": ["cat"],
                "anchor": "dog",
                "seed": 110,
                "device": "cpu",
                "out_dir": str(out_esd),
                "hparams": {
                    "variant": variant,
                    "iterations": 2,
                    "sampling_steps": 4,
                    "lr": 1e-4,
                },
            }
        )
        done_esd = run_spec(spec_esd)
        assert done_esd.status == "ok"
        assert done_esd.metrics["max_frozen_abs_diff"] == 0.0
        assert done_esd.metrics["n_changed"] > 0
        assert (out_esd / "edited.safetensors").is_file()

    # EraseFlow 3D packed flow-SDE logprob helper sanity + Runner LoRA export
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    sched.set_timesteps(4, device="cpu")
    sample = torch.randn(1, 16, 16)
    out_s, log_pf, log_pb = eraseflow.flux_sde_step_with_logprob(
        sched, torch.randn_like(sample), sched.timesteps[0], sample, calculate_pb=True
    )
    assert out_s.shape == sample.shape and torch.isfinite(log_pf).all() and torch.isfinite(log_pb).all()

    out_ef = tmp_path / "run_flux_eraseflow"
    spec_ef = RunSpec.model_validate(
        {
            "method": "eraseflow",
            "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "seed": 112,
            "device": "cpu",
            "out_dir": str(out_ef),
            "hparams": {
                "lora_rank": 2,
                "lora_alpha": 2,
                "num_epochs": 2,
                "switch_epoch": 1,
                "num_steps": 4,
                "early_pool": 2,
                "early_substeps": 1,
                "late_substeps": 1,
            },
        }
    )
    done_ef = run_spec(spec_ef)
    assert done_ef.status == "ok"
    assert (out_ef / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out_ef / "edited.safetensors").is_file()
    assert done_ef.metrics["n_merged_edited_keys"] > 0

    # The FLUX evaluation keeps the LoRA separate: same output as the merged weights
    path = Path(__file__).resolve().parents[1] / "scripts/eval/gpu_repro_flux.py"
    mod_spec = importlib.util.spec_from_file_location("gpu_repro_flux", path)
    runner = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(runner)
    ref = BackboneRef(id="tiny-flux", path=tiny_flux_dir, dtype="float32")
    base, merged, lora = (load_backbone(ref, device="cpu") for _ in range(3))
    merged.load_delta(out_ef, strict_base=True)
    runner.attach_lora(lora.transformer, out_ef / "lora_adapter")
    shape, img_ids = base.default_packed_latent_shape(1)
    x = torch.randn(shape)
    outs = []
    for bb in (base, merged, lora):
        cond = bb.encode(["cat"])
        cond.extras["img_ids"] = img_ids
        outs.append(bb.predict(x, torch.tensor([500.0]), cond, guidance=3.5))
    assert torch.allclose(outs[1], outs[2], atol=1e-5)
    assert not torch.allclose(outs[0], outs[2], atol=1e-7)


def test_flux_dynamic_shifting_scheduler_across_flow_methods(tiny_flux_dir: Path, tmp_path: Path) -> None:
    dyn_dir = tmp_path / "tiny_flux_dynamic_shift"
    shutil.copytree(tiny_flux_dir, dyn_dir)
    sched_cfg_path = dyn_dir / "scheduler" / "scheduler_config.json"
    cfg = json.loads(sched_cfg_path.read_text(encoding="utf-8"))
    cfg.update(
        {
            "use_dynamic_shifting": True,
            "base_image_seq_len": 256,
            "max_image_seq_len": 4096,
            "base_shift": 0.5,
            "max_shift": 1.15,
            "shift": 3.0,
        }
    )
    sched_cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    bb = load_backbone(BackboneRef(id="tiny-flux-dyn", path=dyn_dir, dtype="float32"), device="cpu")
    assert bb.timesteps(4).shape == (4,)
    den = bb.denoise_to(1, bb.encode(["cat"], grad=False), seed=0, n_steps=4, guidance_scale=3.5)
    assert torch.isfinite(den).all()

    method_cases = [
        ("esd", {"variant": "esd-x", "iterations": 1, "sampling_steps": 4, "lr": 1e-4}),
        (
            "eraseflow",
            {
                "lora_rank": 2,
                "lora_alpha": 2,
                "num_epochs": 1,
                "switch_epoch": 1,
                "num_steps": 4,
                "early_pool": 2,
                "early_substeps": 1,
                "late_substeps": 1,
            },
        ),
        ("eraseanything", {"lora_rank": 2, "iterations": 2, "num_images": 1}),
    ]
    for method_id, hparams in method_cases:
        out_dir = tmp_path / f"run_dyn_{method_id}"
        spec = RunSpec.model_validate(
            {
                "method": method_id,
                "backbone": {"id": "tiny-flux-dyn", "path": str(dyn_dir), "dtype": "float32"},
                "erase": ["cat"],
                "anchor": "dog",
                **({"preserve": ["tree"]} if method_id == "eraseanything" else {}),
                "seed": 123,
                "device": "cpu",
                "out_dir": str(out_dir),
                "hparams": hparams,
            }
        )
        done = run_spec(spec)
        assert done.status == "ok", f"{method_id} failed on dynamic shifting FLUX"
        assert (out_dir / "edited.safetensors").is_file()


def test_flux_schedule_and_training_size_match_flux_pipeline() -> None:
    from ceu.backbones.flux_mmdit import set_flux_scheduler_timesteps

    sched = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=3.0, use_dynamic_shifting=True,
        base_image_seq_len=256, max_image_seq_len=4096, base_shift=0.5, max_shift=1.15,
    )
    set_flux_scheduler_timesteps(sched, 20, "cpu", image_seq_len=4096)
    # FluxPipeline starts from sigmas 1 .. 1/20; the shift exp(1.15) maps 0.05 to 0.1425
    assert float(sched.sigmas[-2]) == pytest.approx(0.1425, abs=1e-3)
    assert float(sched.sigmas[0]) == pytest.approx(1.0)


def test_uce_flux_uses_one_token_per_prompt() -> None:
    from ceu.methods.uce import last_subject_token

    tokens = torch.arange(5.0)[:, None]
    assert last_subject_token(tokens, torch.tensor([1, 1, 1, 0, 0])).item() == 1.0
    assert last_subject_token(tokens, torch.tensor([1, 0, 0, 0, 0])).item() == 4.0  # empty prompt
