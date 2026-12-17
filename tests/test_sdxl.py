# MIT License — Copyright (c) 2026 CEUniverse authors
"""SDXL backbone against diffusers' own pipeline, and every method that supports SDXL on a tiny model."""
from __future__ import annotations

import logging

import numpy as np
import pytest
import torch
from diffusers import StableDiffusionXLPipeline

from ceu.backbones.base import load_backbone
from ceu.eval.artifacts import attach_saved_artifact
from ceu.methods import emcid, safree, uce
from ceu.runner import run as run_method
from ceu.spec import BackboneRef, RunSpec

LOG = logging.getLogger("test")
PROMPTS = ["van gogh painting of a church", "a cat"]
METHODS = {
    "uce": {},
    "esd": {"iterations": 2, "sampling_steps": 3, "lr": 1e-3},
    "spm": {"iterations": 2, "max_denoising_steps": 3, "sampling_batch_size": 2, "lr_warmup_steps": 0},
    "safetydpo": {"steps": 2, "ddim_steps": 2},
    "emcid": {"edit_layers": [0, 1], "edit_layers_2": [1, 2], "v_num_grad_steps": 2, "sample_steps": 2},
    "safree": {},
    "casteer": {"mode": "style", "num_prompts": 2, "steps": 3, "per_step": False},
    "concept_steerers": {
        "layer": 1, "layer_2": 2, "k": 4, "auxk": 8, "batch_size": 64, "total_training_tokens": 256,
        "strength": -5.0, "train_prompts": PROMPTS,
    },
}


def _pipe(path, **kw):
    pipe = StableDiffusionXLPipeline.from_pretrained(path, add_watermarker=False, **kw)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def test_encode_matches_pipeline(sdxl_bb, tiny_sdxl_dir) -> None:
    tokens, _, pooled, _ = _pipe(tiny_sdxl_dir).encode_prompt(PROMPTS, do_classifier_free_guidance=False)
    cond = sdxl_bb.encode(PROMPTS)
    assert sdxl_bb.family == "sdxl_unet"
    torch.testing.assert_close(cond.tokens, tokens)
    torch.testing.assert_close(cond.pooled, pooled)
    assert sdxl_bb.default_size == 16 and cond.extras["time_ids"].tolist() == [[16, 16, 0, 0, 16, 16]] * 2


def test_sample_matches_pipeline(sdxl_bb, tiny_sdxl_dir) -> None:
    ours = sdxl_bb.sample([PROMPTS[0]], [3], steps=3, guidance_scale=5.0)[0]
    theirs = _pipe(tiny_sdxl_dir)(
        PROMPTS[0], num_inference_steps=3, guidance_scale=5.0, height=16, width=16, generator=torch.Generator("cpu").manual_seed(3)
    ).images[0]
    np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))


def test_denoise_to_follows_the_same_ode_as_euler(sdxl_bb) -> None:
    """DDIM latents, which the methods train on, are Euler's latents divided by sqrt(sigma^2 + 1)."""
    from diffusers import EulerDiscreteScheduler

    cond, uncond = sdxl_bb.encode([PROMPTS[0]]), sdxl_bb.encode([""])
    ddim = sdxl_bb.denoise_to(5, cond, seed=0, n_steps=10, guidance_scale=5.0, uncond=uncond)
    euler = EulerDiscreteScheduler.from_config(sdxl_bb.scheduler.config)
    euler.set_timesteps(10)
    x = torch.randn(ddim.shape, generator=torch.Generator("cpu").manual_seed(0)) * (euler.sigmas[0] ** 2 + 1) ** 0.5
    with torch.no_grad():
        for t in euler.timesteps[:5]:
            x = euler.step(sdxl_bb.predict_cfg(euler.scale_model_input(x, t), t, cond, uncond, 5.0), t, x).prev_sample
    torch.testing.assert_close(x / (euler.sigmas[5] ** 2 + 1) ** 0.5, ddim, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("method", METHODS)
def test_method_changes_the_image_and_reloads(method, sdxl_bb, tiny_sdxl_dir, tmp_path) -> None:
    ref = BackboneRef(id="tiny-sdxl", path=tiny_sdxl_dir, dtype="float32")
    spec = RunSpec(
        method=method, backbone=ref, erase=["van gogh painting"], anchor="" if method in ("safree", "concept_steerers") else "a painting",
        hparams=METHODS[method], seed=0, device="cpu", out_dir=tmp_path / "out",
    )
    args = (["van gogh painting of a church"], [0])
    before = np.asarray(sdxl_bb.sample(*args, steps=2)[0]).astype(int)
    run_method(spec)
    attach_saved_artifact(sdxl_bb, tmp_path / "out")
    edited = sdxl_bb.sample(*args, steps=2)[0]
    assert np.abs(np.asarray(edited).astype(int) - before).max() > 0
    again = load_backbone(ref, device="cpu")
    attach_saved_artifact(again, tmp_path / "out")
    np.testing.assert_array_equal(np.asarray(again.sample(*args, steps=2)[0]), np.asarray(edited))


def test_uce_maps_the_last_subject_token(sdxl_bb) -> None:
    layer = sdxl_bb.cross_attn_layers()[0]
    old = uce.last_subject_token(*(x[0] for x in (sdxl_bb.encode(["van gogh"]).tokens, sdxl_bb.encode(["van gogh"]).mask)))
    new = uce.last_subject_token(*(x[0] for x in (sdxl_bb.encode(["art"]).tokens, sdxl_bb.encode(["art"]).mask)))
    want = layer.to_v(new).detach()
    spec = RunSpec(method="uce", backbone=BackboneRef(id="t", path=sdxl_bb.source), erase=["van gogh"], anchor="art", out_dir="x")
    gap = (layer.to_v(old) - want).norm()
    uce.run(sdxl_bb, spec, uce.HParams(lamb=1e-4), LOG)
    assert (layer.to_v(old) - want).norm() < 0.05 * gap


def test_emcid_delta_reaches_the_unet_condition(sdxl_bb) -> None:
    """Also after an earlier encode, which makes transformers install its recording hooks."""
    sdxl_bb.encode(PROMPTS)
    encoders = [
        emcid._Encoder("text_encoder", sdxl_bb.text_encoder, sdxl_bb.tokenizer, [1], 1.0),
        emcid._Encoder("text_encoder_2", sdxl_bb.text_encoder_2, sdxl_bb.tokenizer_2, [2], 1.0),
    ]
    inputs = [emcid._tokenize(e.tokenizer, PROMPTS, sdxl_bb.device) for e in encoders]
    before, _ = emcid._encode(sdxl_bb, encoders, inputs)
    for e, x in zip(encoders, inputs):
        emcid._Delta(e, x).value.data.fill_(1.0)
    after, _ = emcid._encode(sdxl_bb, encoders, inputs)
    shift = (after.tokens - before.tokens).detach()
    want = torch.zeros_like(shift)
    want[torch.arange(2), emcid._subject_token_positions(inputs[0]["attention_mask"])] = 1.0
    torch.testing.assert_close(shift, want, atol=1e-5, rtol=0)


def test_safree_leaves_first_encoder_pooled_and_negative_alone(sdxl_bb) -> None:
    prompts = ["van gogh painting of a church", "van gogh, starry night"]
    base = sdxl_bb.encode(prompts)
    spec = RunSpec(method="safree", backbone=BackboneRef(id="t", path=sdxl_bb.source), erase=["van gogh", "starry night"], out_dir="x")
    safree.run(sdxl_bb, spec, safree.HParams(), LOG)
    assert sdxl_bb.default_negative_prompt == prompts[1]
    got = sdxl_bb.encode(prompts)
    torch.testing.assert_close(got.tokens[..., :32], base.tokens[..., :32])
    torch.testing.assert_close(got.pooled, base.pooled)
    torch.testing.assert_close(got.tokens[1], base.tokens[1])
    assert not torch.allclose(got.tokens[0, :, 32:], base.tokens[0, :, 32:])
    safree.remove_safree_hooks(sdxl_bb)
    assert sdxl_bb.default_negative_prompt is None


def test_unsupported_method_is_rejected(tiny_sdxl_dir, tmp_path) -> None:
    ref = BackboneRef(id="tiny-sdxl", path=tiny_sdxl_dir, dtype="float32")
    spec = RunSpec(method="mace", backbone=ref, erase=["van gogh"], out_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="sdxl_unet"):
        run_method(spec)
