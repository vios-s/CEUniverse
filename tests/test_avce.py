# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for AVCE against functions retyped from the authors' train_avce.py."""
from __future__ import annotations

import copy
import numpy as np
import pytest
import torch

from ceu.backbones.base import load_backbone, unet_inputs
from ceu.eval.artifacts import attach_saved_artifact
from ceu.methods import avce
from ceu.runner import run as run_method
from ceu.spec import BackboneRef, RunSpec
from reference import avce_reference as ref


def test_masks_match_upstream() -> None:
    W, c, empty = torch.randn(40, 16), torch.randn(16), torch.randn(16)
    vecs = [torch.randn(16) for _ in range(3)]
    for fn_ours, fn_ref in (
        (lambda: avce.mi_softmask(W, c, empty, 2.0, 0.01), lambda: ref._compute_mi_softmask_emptyneg(W, c, empty, noise_sigma=0.01)),
        (lambda: avce.entropy_factor(W, vecs, 7, 20, 0.01), lambda: ref._compute_entropy_factor(W, vecs, 7, 20, 0.01)),
    ):
        torch.manual_seed(3)
        ours = fn_ours()
        torch.manual_seed(3)
        torch.testing.assert_close(ours, fn_ref(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("family", ["sd", "sdxl"])
def test_mus_edit_matches_upstream(family, fresh_tiny_bb, sdxl_bb) -> None:
    bb = fresh_tiny_bb if family == "sd" else sdxl_bb
    unet = copy.deepcopy(bb.unet)
    before = {k: p.detach().clone() for k, p in unet.named_parameters()}
    hp = avce.HParams(concept_type="art", mus_entropy_samples=3)

    def encode(texts):
        c = bb.encode(texts)
        return c.tokens, c.mask

    torch.manual_seed(0)
    ref.mus_edit_stage(unet, encode, ["van gogh", "monet"], "art", p=2.0, alpha_min=0.8, entropy_samples=3)
    torch.manual_seed(0)
    avce.mus_edit(bb, ["van gogh", "monet"], hp)
    ours, theirs = dict(bb.unet.named_parameters()), dict(unet.named_parameters())
    keys = [k for k in ours if "attn2.to_k" in k or "attn2.to_v" in k]
    assert keys
    for k in ours:
        torch.testing.assert_close(ours[k], theirs[k], atol=1e-4, rtol=1e-4)
    assert all(not torch.equal(ours[k], before[k]) for k in keys)


def test_pcgrad_and_hcm_match_upstream() -> None:
    params = [torch.nn.Parameter(torch.randn(5, 3)), torch.nn.Parameter(torch.randn(4))]
    targets = [torch.randn(5, 3) for _ in range(3)]
    losses = [((params[0] - t) ** 2).sum() + (params[1] * i).sum() for i, t in enumerate(targets)]
    torch.manual_seed(1)
    ours = avce.pcgrad_merge(losses, params, [0.5, 1.0, 2.0])
    torch.manual_seed(1)
    theirs = ref.pcgrad_merge(losses, params, weights=[0.5, 1.0, 2.0])
    for a, b in zip(ours, theirs):
        torch.testing.assert_close(a, b)
    concepts = ["a", "b", "c", "d", "e"]
    ema = {c: float(i + 1) for i, c in enumerate(concepts)}
    np.random.seed(2)
    ours_c = avce.hard_concept_sample(concepts, 3, ema)
    np.random.seed(2)
    assert ours_c == ref.weighted_sample_without_replacement(concepts, 3, ref.hcm_probs(concepts, ema))


def test_paia_matches_upstream_including_leaked_student_grads(fresh_tiny_bb) -> None:
    bb = fresh_tiny_bb
    teacher = copy.deepcopy(bb.unet).requires_grad_(False)
    with torch.no_grad():  # the student differs from the teacher after stage 1
        for p in bb.parameters("text_kv").values():
            p.add_(0.05 * torch.randn_like(p))
    student_ref = copy.deepcopy(bb.unet)
    cond = bb.encode(["a cat"])
    ts = torch.arange(999, 0, -20)
    shape = (1, 4, bb.unet.config.sample_size, bb.unet.config.sample_size)
    torch.manual_seed(5)
    ours = avce.paia_attack(teacher, bb.unet, cond, ts, shape, 3, 1e-2)
    torch.manual_seed(5)
    theirs = ref.run_paia_attack(ts, teacher, student_ref, cond.tokens, {}, shape, 3, 1e-2)
    torch.testing.assert_close(ours, theirs)
    k = "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight"
    g_ours, g_ref = dict(bb.unet.named_parameters())[k].grad, dict(student_ref.named_parameters())[k].grad
    assert g_ours is not None and g_ours.abs().sum() > 0
    torch.testing.assert_close(g_ours, g_ref)


def _spec(path, out, erase, **hp):
    return RunSpec(
        method="avce", backbone=BackboneRef(id="tiny", path=path, dtype="float32"), erase=erase,
        hparams={"iterations": 3, "num_inference_steps": 4, "adv_steps": 2, "mus_entropy_samples": 2, "concept_batch": 2, **hp},
        seed=0, device="cpu", out_dir=out,
    )


@pytest.mark.parametrize("family", ["sd", "sdxl"])
def test_run_and_reload(family, tiny_dir, tiny_sdxl_dir, tmp_path) -> None:
    path = tiny_dir if family == "sd" else tiny_sdxl_dir
    spec = _spec(path, tmp_path / "out", ["cat", "dog", "car"])
    base = load_backbone(spec.backbone, device="cpu")
    assert run_method(spec).status == "ok"
    again = load_backbone(spec.backbone, device="cpu")
    attach_saved_artifact(again, tmp_path / "out")
    x = torch.randn(1, 4, base.unet.config.sample_size, base.unet.config.sample_size, generator=torch.Generator().manual_seed(0))
    t, c = torch.tensor([500]), base.encode(["a cat"])
    with torch.no_grad():
        diff = (again.unet(x, t, **unet_inputs(c)).sample - base.unet(x, t, **unet_inputs(c)).sample).abs().max()
    assert diff > 1e-6
    changed = {k for k, p in again.unet.named_parameters() if not torch.equal(p, dict(base.unet.named_parameters())[k])}
    assert changed and all("attn2.to_k" in k or "attn2.to_v" in k for k in changed)
