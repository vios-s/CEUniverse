# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for Concept Steerers against functions retyped from the authors' code."""
from __future__ import annotations

import itertools
import logging
from pathlib import Path

import pytest
import torch
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file

from ceu.methods import concept_steerers as cs
from ceu.runner import run as run_spec
from ceu.spec import RunSpec
from reference import concept_steerers_reference as ref

LOG = logging.getLogger("test_concept_steerers")
PROMPTS = ["a cat", "a dog on a sofa", "a tree", "naked person", "a red car", "", "a house by the sea", "an old man"]
TINY = {
    "layer": 1,
    "k": 4,
    "auxk": 8,
    "batch_size": 64,
    "total_training_tokens": 64 * 20,
    "dead_toks_threshold": 64 * 3,
}


def _spec(tiny_dir: Path, out_dir: Path, **hparams) -> RunSpec:
    return RunSpec.model_validate(
        {
            "method": "concept_steerers",
            "backbone": {"id": "tiny-sd", "path": str(tiny_dir), "dtype": "float32"},
            "erase": ["naked", "nude"],
            "seed": 51,
            "device": "cpu",
            "out_dir": str(out_dir),
            "hparams": hparams,
        }
    )


def test_defaults_are_upstreams() -> None:
    hp = cs.HParams()
    assert (hp.layer, hp.expansion_factor, hp.k, hp.auxk, hp.auxk_coef) == (9, 4, 32, 256, 1 / 32)
    assert (hp.lr, hp.batch_size, hp.total_training_tokens, hp.dead_toks_threshold) == (4e-4, 4096, 4 * 10**8, 10**7)
    assert hp.strength == -0.5


def test_training_matches_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = torch.Generator().manual_seed(0)
    data = torch.randn(40, 64, 12, generator=gen) * 2 + 1.5
    monkeypatch.setattr(cs, "_batches", lambda acts, bs: iter(data))
    hp = cs.HParams(k=3, auxk=6, batch_size=64, total_training_tokens=64 * 30 - 10, dead_toks_threshold=130, lr=1e-2)

    torch.manual_seed(3)
    theirs = ref.SparseAutoencoder(48, 12, k=3, auxk=6, dead_steps_threshold=130 // 64, auxk_coef=1 / 32)
    batches = iter(data)
    n_aux_steps = ref.train_ksae_on_sd(
        theirs, lambda: next(batches), batch_size=64, total_training_tokens=64 * 30 - 10, lr=1e-2, eps=6.25e-10
    )
    assert n_aux_steps > 10  # the auxiliary loss on dead latents takes part

    torch.manual_seed(3)
    ours, metrics = cs.train_sae(data[0], hp, LOG)
    assert metrics["sae_steps"] == 30
    assert ours.state_dict().keys() == theirs.state_dict().keys()
    for key, value in theirs.state_dict().items():
        torch.testing.assert_close(ours.state_dict()[key], value, atol=1e-4, rtol=1e-4, msg=key)


def test_batches_cover_each_epoch_once() -> None:
    acts = torch.arange(10.0)[:, None]
    got = list(itertools.islice(cs._batches(acts, 4), 6))
    assert [len(b) for b in got] == [4, 4, 2, 4, 4, 2]
    assert torch.equal(torch.cat(got[:3]).sort(dim=0).values, acts)


def test_steering_matches_upstream_hooks(fresh_tiny_bb, tiny_dir: Path, tmp_path: Path) -> None:
    bb = fresh_tiny_bb
    pipe = StableDiffusionPipeline(
        vae=bb.vae,
        text_encoder=bb.text_encoder,
        tokenizer=bb.tokenizer,
        unet=bb.unet,
        scheduler=bb.scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )

    def encode(prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            return pipe.encode_prompt(prompt, "cpu", 1, True)

    before = encode("a naked person")
    concept = cs.collect_activations(bb, ["naked, nude"], 1)[0]
    hp = cs.HParams(train_prompts=PROMPTS, strength=-0.7, **TINY)
    res = cs.run(bb, _spec(tiny_dir, tmp_path / "x"), hp, LOG)
    ours = encode("a naked person")
    batched = bb.encode(["a naked person", ""], grad=False).tokens

    cs.remove_steering_hooks(bb)
    for restored, original in zip(encode("a naked person"), before):
        assert torch.equal(restored, original)

    sae = ref.SparseAutoencoder(128, 32, k=4, auxk=8, dead_steps_threshold=3, auxk_coef=1 / 32)
    sae.load_state_dict({k.removeprefix("sae."): v for k, v in res["hook_tensors"].items() if k.startswith("sae.")})
    feature = ref.steering_feature(sae, concept, -0.7)
    hook = ref.modulate_hook_prompt(sae, feature, None)
    # Upstream's transformers returns the layer output in a tuple.
    layer = cs._layers(bb, 1)[0]
    handle = layer.register_forward_hook(lambda m, i, o: hook(m, i, (o,))[0])
    theirs = encode("a naked person")
    handle.remove()
    for mine, upstream, original in zip(ours, theirs, before):
        torch.testing.assert_close(mine, upstream, atol=1e-5, rtol=1e-5)
        assert (mine - original).abs().max() > 1e-3
    torch.testing.assert_close(batched, torch.cat(theirs), atol=1e-5, rtol=1e-5)


def test_runner_trains_from_csv_and_reuses_the_sae(tiny_dir: Path, tmp_path: Path) -> None:
    csv_path = tmp_path / "prompts.csv"
    csv_path.write_text("prompt,evaluation_seed\n" + "".join(f'"{p}",1\n' for p in PROMPTS), encoding="utf-8")
    first = run_spec(_spec(tiny_dir, tmp_path / "a", train_prompts=str(csv_path), **TINY))
    assert first.metrics["sae_steps"] == 20
    a = load_file(tmp_path / "a/hook_tensors.safetensors")

    # The same k-SAE saved by our runner, and in upstream's state_dict.pth format.
    pth = tmp_path / "state_dict.pth"
    torch.save({"state_dict": {k.removeprefix("sae."): v for k, v in a.items() if k.startswith("sae.")}}, pth)
    for name, path in (("b", tmp_path / "a/hook_tensors.safetensors"), ("c", pth)):
        done = run_spec(_spec(tiny_dir, tmp_path / name, sae_checkpoint_path=str(path), layer=1, strength=-0.7))
        assert "sae_steps" not in done.metrics
        other = load_file(tmp_path / name / "hook_tensors.safetensors")
        assert other.keys() == a.keys() and all(torch.equal(other[k], a[k]) for k in a)
    assert not (tmp_path / "a/edited.safetensors").exists()


def test_needs_a_source_for_the_sae(fresh_tiny_bb, tiny_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="train_prompts"):
        cs.run(fresh_tiny_bb, _spec(tiny_dir, tmp_path / "x"), cs.HParams(layer=1), LOG)
