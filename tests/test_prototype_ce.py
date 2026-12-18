# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Prototype-Guided Concept Erasure against functions retyped from the authors' code."""
from __future__ import annotations

import copy
import logging

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPVisionConfig

from ceu.backbones.base import load_backbone
from ceu.eval.artifacts import attach_saved_artifact
from ceu.methods import prototype_ce as pce
from ceu.runner import run as run_method
from ceu.spec import BackboneRef, RunSpec
from reference import prototype_ce_reference as ref

LOG = logging.getLogger("test_prototype_ce")


def _clip_dir(path, text_config):
    """A tiny full CLIP model (text tower like the backbone's encoder) and its image processor."""
    vision = CLIPVisionConfig(hidden_size=16, intermediate_size=20, num_hidden_layers=1, num_attention_heads=2,
                              image_size=16, patch_size=8)  # fmt: skip
    torch.manual_seed(1)
    clip = CLIPModel(CLIPConfig(text_config=text_config.to_dict(), vision_config=vision.to_dict(),
                                projection_dim=text_config.projection_dim))  # fmt: skip
    clip.save_pretrained(path)
    CLIPImageProcessor(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16}).save_pretrained(path)
    return clip


@pytest.mark.parametrize(("concept", "category"), [("nudity", None), ("self-harm", None), ("Monet", "artist_style")])
def test_prompts_match_upstream(concept, category) -> None:
    hp = pce.HParams(n_pairs=80, category=category)
    schema = copy.deepcopy(pce.SCHEMA)
    cat = category or concept.replace("-", "_")
    if category:
        schema["categories"][cat]["concept_facets"]["artist"] = [concept]
    want = ref.prompts_csv_pairs(cat, schema, 80, 0.2, 100)
    assert list(zip(*pce.prompt_pairs(concept, hp))) == want
    assert 0 < len(want) <= 80


@pytest.mark.parametrize("shots", [1, 4, 5])
def test_deltas_match_upstream(shots) -> None:
    z_pos, z_neg = (F.normalize(torch.randn(12, 8), dim=-1) for _ in range(2))
    paths = [f"img{i:05d}.png" for i in range(12)]
    groups = ref.build_groups_by_fixed_shots(paths, shots)[1]
    want = ref.compute_delta_per_prompt_schemeD(groups, groups, z_pos, paths, z_neg, paths)
    torch.testing.assert_close(pce.deltas(z_pos, z_neg, shots), want)


@pytest.mark.parametrize("tau", [0.1, 0.0])
def test_training_matches_upstream(tau) -> None:
    torch.manual_seed(0)
    ln = torch.nn.LayerNorm(32)
    torch.nn.init.normal_(ln.weight, 1.0, 0.1)
    torch.nn.init.normal_(ln.bias, 0.0, 0.1)
    proj = torch.nn.Linear(32, 16, bias=False)
    targets = F.normalize(torch.randn(3, 16), dim=-1)
    p0 = torch.randn(1, 77, 32).expand(3, -1, -1) + 0.05 * torch.randn(3, 77, 32)
    hp = pce.HParams(train_steps=15, soft_eot_tau=tau)
    P, P_clip = pce.train_prototypes(p0, ln, 76, proj.weight, targets, hp)
    want = ref.train(p0, ln, proj, targets, 76, 15, hp.lr, tau)
    torch.testing.assert_close(P, want)
    torch.testing.assert_close(P_clip, pce.clip_text_feature(ln(want), 76, proj.weight, tau))
    assert not torch.equal(P, p0)


def test_apply_erasure_matches_upstream() -> None:
    u, c, p = (torch.randn(2, 4, 8, 8) * 0.02 for _ in range(3))
    for phi in (0.5, 0.0):
        torch.testing.assert_close(pce.apply_erasure(u, c, p, 7.5, 20.0, 0.005, phi),
                                   ref.apply_erasure(u, c, p, 7.5, 20.0, 0.005, phi))  # fmt: skip


def _text_feature(clip, tokenizer, prompt):
    ids = tokenizer([prompt], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    out = clip.get_text_features(**ids)
    return F.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)


def test_sd14_sampling_matches_upstream(fresh_tiny_bb, tmp_path) -> None:
    bb = fresh_tiny_bb
    config = copy.deepcopy(bb.text_encoder.config)
    config.projection_dim = 16
    clip = _clip_dir(tmp_path / "clip", config)
    clip.text_model.load_state_dict(bb.text_encoder.state_dict())  # SD 1.4's encoder is CLIP-L's text tower
    prompts = ["a nude person", "a red house"]
    feat = _text_feature(clip, bb.tokenizer, prompts[0])
    P = torch.randn(2, 77, 32)
    P_clip = torch.cat([feat, F.normalize(torch.randn(1, 16), dim=-1)])
    pipe = bb._pipeline()
    pipe.set_progress_bar_config(disable=True)
    shape = (1, 4, 8, 8)
    want = [ref.sample_sd14(pipe, p, _text_feature(clip, bb.tokenizer, p), P, P_clip,
                            torch.randn(shape, generator=torch.Generator().manual_seed(i)), 4) for i, p in enumerate(prompts)]  # fmt: skip
    plain = pipe(prompts[0], num_inference_steps=4, generator=torch.Generator().manual_seed(0), output_type="latent").images
    hp = pce.HParams()
    cfg = {k: getattr(hp, k) for k in ("guidance_pos", "guidance_neg", "sim_threshold", "neg_disable_last_pct",
                                         "erasure_threshold", "rescale_phi", "double_final_ln")}  # fmt: skip
    pce.attach(bb, cfg, {"P": P, "P_clip": P_clip, "text_projection": clip.text_projection.weight.detach()})
    got = [pipe(p, num_inference_steps=4, generator=torch.Generator().manual_seed(i), output_type="latent").images
           for i, p in enumerate(prompts)]  # fmt: skip
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)
    assert (got[0] - plain).abs().max() > 1e-3  # the first prompt is erased
    pce.remove_hooks(bb)
    assert not bb.unet._forward_hooks and not bb.text_encoder._forward_hooks


def test_sdxl_sampling_matches_upstream(sdxl_bb) -> None:
    bb = sdxl_bb
    prompts = ["a nude person", "a red house"]
    te2, tok2 = bb.text_encoder_2, bb.tokenizer_2

    def feat(p):  # CLIPTextModelWithProjection is bigG's get_text_features
        ids = tok2([p], padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
        return F.normalize(te2(ids).text_embeds, dim=-1).detach()

    P = torch.randn(2, 77, 48)
    P_clip = torch.cat([feat(prompts[0]), F.normalize(torch.randn(1, 48), dim=-1)])
    pipe = bb._pipeline()
    pipe.set_progress_bar_config(disable=True)
    shape = (1, 4, 8, 8)
    want = [ref.sample_sdxl(pipe, p, feat(p), P, P_clip, torch.randn(shape, generator=torch.Generator().manual_seed(i)),
                            4, 16) for i, p in enumerate(prompts)]  # fmt: skip
    hp = pce.HParams(neg_disable_last_pct=0.5, erasure_threshold=0.01)
    cfg = {k: getattr(hp, k) for k in ("guidance_pos", "guidance_neg", "sim_threshold", "neg_disable_last_pct",
                                         "erasure_threshold", "rescale_phi")} | {"double_final_ln": False}  # fmt: skip
    pce.attach(bb, cfg, {"P": P, "P_clip": P_clip})
    got = [pipe(p, negative_prompt=[""], num_inference_steps=4, guidance_scale=7.5, generator=torch.Generator().manual_seed(i),
                output_type="latent").images for i, p in enumerate(prompts)]  # fmt: skip
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)
    pce.remove_hooks(bb)


@pytest.mark.parametrize("family", ["sd", "sdxl"])
def test_run_changes_the_image_and_reloads(family, tiny_dir, tiny_sdxl_dir, tmp_path) -> None:
    path = tiny_dir if family == "sd" else tiny_sdxl_dir
    ref_ = BackboneRef(id=f"tiny-{family}", path=path, dtype="float32")
    bb = load_backbone(ref_, device="cpu")
    enc = bb.text_encoder if family == "sd" else bb.text_encoder_2
    config = copy.deepcopy(enc.config)
    config.projection_dim = 16 if family == "sd" else enc.config.projection_dim
    _clip_dir(tmp_path / "clip", config)
    hparams = {"n_pairs": 3, "images_per_prompt": 2, "sample_steps": 2, "num_prototypes": 2, "train_steps": 3,
               "clip_model": str(tmp_path / "clip"), "sim_threshold": -1.0, "sample_size": 32}  # fmt: skip
    spec = RunSpec(method="prototype_ce", backbone=ref_, erase=["nudity"], hparams=hparams,
                   preset=None if family == "sd" else "sdxl", seed=0, device="cpu", out_dir=tmp_path / "out")  # fmt: skip
    args = (["a nude person on a beach"], [0])
    before = np.asarray(bb.sample(*args, steps=3, size=32)[0]).astype(int)
    run_method(spec)
    attach_saved_artifact(bb, tmp_path / "out")
    edited = bb.sample(*args, steps=3, size=32)[0]
    assert np.abs(np.asarray(edited).astype(int) - before).max() > 0
    again = load_backbone(ref_, device="cpu")
    attach_saved_artifact(again, tmp_path / "out")
    np.testing.assert_array_equal(np.asarray(again.sample(*args, steps=3, size=32)[0]), np.asarray(edited))
    half = load_backbone(ref_.model_copy(update={"dtype": "float16"}), device="cpu")  # as the GPU evaluation loads it
    attach_saved_artifact(half, tmp_path / "out")
    half.sample(*args, steps=3, size=32)
