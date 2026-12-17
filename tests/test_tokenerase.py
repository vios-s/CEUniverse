# MIT License — Copyright (c) 2026 CEUniverse authors
"""TokenErase against the authors' code (tests/reference/tokenerase_reference.py) on the tiny SD model."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from diffusers import DDPMScheduler

from ceu.backbones.tiny import make_tiny_sd
from ceu.methods import tokenerase
from ceu.spec import RunSpec
from reference import tokenerase_reference as upstream

PROMPTS = ["a cat", "a cat.", "cat?!", "a \"cat\"", "x" * 74, "x" * 73, "x" * 90, "it's 2 cats"]


def _spec(tiny_dir: Path, **extra) -> RunSpec:
    return RunSpec.model_validate(
        {
            "method": "tokenerase",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["cat"],
            "anchor": "dog",
            "seed": 3,
            "device": "cpu",
            "out_dir": str(tiny_dir / "unused"),
            **extra,
        }
    )


def test_appended_ids_and_scaled_output_equal_upstream(tmp_path: Path) -> None:
    ours, theirs = make_tiny_sd(tmp_path / "sd"), make_tiny_sd(tmp_path / "sd")
    vec = torch.randn(32)
    theirs.tokenizer.add_tokens(["<t>"])
    theirs.text_encoder.resize_token_embeddings(len(theirs.tokenizer))
    theirs.text_encoder.get_input_embeddings().weight.data[-1] = vec

    plain_empty = ours.encode([""]).tokens
    tokenerase.install_tokenerase_hook(ours, vec, 2.0)
    assert torch.equal(ours.encode([""]).tokens, plain_empty)  # the unconditional branch has no token
    for p in PROMPTS:
        ids = upstream.text_tokenize(theirs.tokenizer, [p + ", <t>"])
        mine, where = tokenerase.append_token(ours.tokenizer, upstream.text_tokenize(ours.tokenizer, [p]))
        assert torch.equal(mine[~where], ids[~where]), p
        assert torch.equal(where, ids == len(theirs.tokenizer) - 1), p
        if where.any():
            expected = upstream.encode_prompts_slider(theirs.tokenizer, theirs.text_encoder, [p + ", <t>"], sc=2.0)
        else:  # a prompt that is too long loses the token
            expected = upstream.encode_prompts(theirs.tokenizer, theirs.text_encoder, [p + ", <t>"])
        assert torch.allclose(ours.encode([p]).tokens, expected, atol=1e-5), p

    tokenerase.remove_tokenerase_hooks(ours)
    assert torch.equal(ours.encode([""]).tokens, plain_empty)
    with pytest.raises(ValueError, match="old"):
        tokenerase.install_tokenerase_hook(ours, vec[None, None], 1.5)


@pytest.mark.parametrize("text_steps", [4, 0, 2], ids=["text", "images", "both"])
def test_trained_token_equals_upstream(tmp_path: Path, monkeypatch, text_steps: int) -> None:
    refs = torch.randn(3, 4, 8, 8)
    monkeypatch.setattr(tokenerase, "_load_or_generate_latents", lambda *a, **k: (refs, []))
    ours, theirs = make_tiny_sd(tmp_path / "sd"), make_tiny_sd(tmp_path / "sd")
    start = ours.text_encoder.get_input_embeddings().weight[ours.tokenizer("x", add_special_tokens=False).input_ids[0]]
    hp = tokenerase.HParams(iterations=4, text_train_steps=text_steps, initializer_token="x", surrogate="tree", lr=1e-2)
    res = tokenerase.run(ours, _spec(tmp_path), hp, logging.getLogger("t"))

    expected, _ = upstream.train(
        theirs.tokenizer,
        theirs.text_encoder,
        theirs.unet,
        DDPMScheduler.from_pretrained(tmp_path / "sd", subfolder="scheduler", clip_sample=False),  # as in SD 1.4
        {"target": "cat", "neutral": "dog", "unconditional": "tree", "guidance_scale": 4},
        "x",
        refs[:, None],
        max_train_steps=4,
        text_train_steps=text_steps,
        lr=1e-2,
        layer_idx=[2, 3],  # the tiny UNet has four transformer blocks, two of them in the up blocks
        reset_counter=True,
        size=8,
        seed=3,
    )
    got = res["hook_tensors"]["eraser_token_embed"]
    assert (expected - start).abs().max() > 1e-2
    assert torch.allclose(got, expected, atol=2e-4)


def test_upstream_injection_is_off_after_the_text_steps(tmp_path: Path) -> None:
    """Why ``text_train_steps >= iterations`` reproduces the released code: its step counter has run out by then."""
    bb = make_tiny_sd(tmp_path / "sd")
    sched = DDPMScheduler.from_pretrained(tmp_path / "sd", subfolder="scheduler")
    _, mrsa = upstream.train(
        bb.tokenizer, bb.text_encoder, bb.unet, sched,
        {"target": "cat", "neutral": "dog", "unconditional": "tree", "guidance_scale": 4}, "x", None,
        max_train_steps=4, text_train_steps=4, lr=1e-2, layer_idx=[2, 3], reset_counter=False, size=8, seed=0,
    )  # fmt: skip
    assert mrsa.cur_step > 50  # after 4 of 200 text steps

    z, ref, cond = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8), torch.randn(1, 77, 32)
    mrsa.use_reference, mrsa.ref_masks = True, [torch.ones(1, 1, 8, 8)]

    def pred(r):
        rows = 2 if r is None else 4
        return upstream.predict_noise_with_reference(bb.unet, sched, torch.tensor(500), z, cond.expand(rows, -1, -1), r, 1)

    with torch.no_grad():
        assert torch.allclose(pred(ref), pred(None), atol=1e-5)
        mrsa.cur_step = 0
        assert not torch.allclose(pred(ref), pred(None), atol=1e-3)


def test_generated_references_leave_the_model_unchanged(tmp_path: Path) -> None:
    bb = make_tiny_sd(tmp_path / "sd")
    weights = {k: p.detach().clone() for k, p in bb._all_param_map().items()}
    processors = dict(bb.unet.attn_processors)
    hp = tokenerase.HParams(iterations=2, text_train_steps=1, ddim_steps=4, num_ref_images=2, initializer_token="x")
    tokenerase.run(bb, _spec(tmp_path), hp, logging.getLogger("t"))
    assert all(torch.equal(p, weights[k]) for k, p in bb._all_param_map().items())
    assert bb.unet.attn_processors == processors
    with pytest.raises(ValueError, match="single token"):
        tokenerase.run(bb, _spec(tmp_path), tokenerase.HParams(), logging.getLogger("t"))
