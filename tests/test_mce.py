# MIT License — Copyright (c) 2026 CEUniverse authors
"""MCE against the authors' functions, on a tiny random FLUX with schnell's settings."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel

from ceu.backbones.base import load_backbone
from ceu.eval.generate import load_eval_backbone
from ceu.methods import mce
from ceu.runner import run as run_spec
from ceu.spec import BackboneRef, RunSpec
from reference import mce_reference as ref

SIZE, STEPS = 16, 3
TEMPLATES = ["{} on a bench", "a street with {}", "{} by a lake"]
KEEP = ["a red car", "two dogs", "a tall tree"]


@pytest.fixture(scope="module")
def schnell_dir(tiny_flux_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny FLUX without guidance embedding; its scheduler already has schnell's shift 1 and no dynamic shifting."""
    out = tmp_path_factory.mktemp("schnell") / "m"
    shutil.copytree(tiny_flux_dir, out)
    torch.manual_seed(1)
    cfg = {**FluxTransformer2DModel.load_config(out, subfolder="transformer"), "guidance_embeds": False, "num_layers": 2}
    FluxTransformer2DModel.from_config(cfg).save_pretrained(out / "transformer")
    return out


@pytest.fixture(scope="module")
def dev_dir(tiny_flux_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("dev") / "m"
    shutil.copytree(tiny_flux_dir, out)
    FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=True).save_pretrained(out / "scheduler")
    return out


def _spec(base: Path, out: Path, **hparams) -> RunSpec:
    return RunSpec.model_validate({
        "method": "mce", "backbone": {"id": "tiny", "path": str(base)}, "erase": ["a cat"], "anchor": "a dog",
        "preserve": KEEP, "seed": 48, "device": "cpu", "out_dir": str(out),
        "hparams": {"templates": TEMPLATES, "resolution": SIZE, "num_steps": STEPS, "filter_ratio": 1.0,
                    "flowedit_model": None, **hparams},
    })


def _pipe(path: Path) -> FluxPipeline:
    pipe = FluxPipeline.from_pretrained(path)
    pipe.transformer.requires_grad_(False)
    return pipe


def _reload(base: Path):
    return load_backbone(BackboneRef(id="tiny", path=base), device="cpu")


def test_hard_concrete_matches_upstream() -> None:
    p = torch.linspace(-6, 6, 4001)
    torch.manual_seed(0)
    ours = mce.hard_concrete(p, 0.5)
    torch.manual_seed(0)
    assert torch.equal(ours, ref.hard_concrete_distribution(p, eps=0.5))


def test_training_matches_upstream(schnell_dir: Path, tmp_path: Path, monkeypatch) -> None:
    """Same lambdas after two epochs: gated layers, gate draws, target, loss, chained gradient, update schedule."""
    captured = {}
    real = mce._train
    monkeypatch.setattr(mce, "_train", lambda *a: captured.setdefault("lambs", real(*a)))
    real_install = mce.install_gates

    def seeded(backbone, mask, names):  # same random stream for both trainers, from the first training pass on
        real_install(backbone, mask, names)
        torch.manual_seed(5)

    monkeypatch.setattr(mce, "install_gates", seeded)
    run_spec(_spec(schnell_dir, tmp_path / "o", epochs=2, beta=0.1))

    pipe = _pipe(schnell_dir)
    gen = lambda p: ref.generate_latents(pipe, p, 48, STEPS, SIZE)[0][-1]  # noqa: E731
    rows = []
    for t, k in zip(TEMPLATES, KEEP):
        rows += [(t.replace("{}", "a cat"), gen(t.replace("{}", "a dog")), 1), (k, gen(k), 0)]
    torch.manual_seed(5)
    ff, norm = ref.train(pipe, rows, 48, STEPS, SIZE, epochs=2, beta=0.1, lr=0.5)
    theirs = [*ff.lambs, *norm.lambs]
    ours = list(captured["lambs"].values())
    assert len(ours) == len(theirs) == 6  # ff, ff_context and norm1_context of two double-stream blocks
    moved = 0
    for a, b in zip(ours, theirs):
        assert torch.allclose(a, b.detach(), atol=1e-4), (a - b).abs().max()
        moved += int(((b - 3).abs() > 0.1).sum())
    assert moved > 20


def test_flowedit_matches_upstream(dev_dir: Path) -> None:
    pipe = _pipe(dev_dir)
    z = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        im = pipe.image_processor.postprocess(pipe.vae.decode(z, return_dict=False)[0])[0]
        x = pipe.vae.encode(pipe.image_processor.preprocess(im)).latent_dist.mode()
    x = (x - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    torch.manual_seed(3)
    theirs = ref.flowedit_flux(pipe, x, "a cat", "a dog")
    torch.manual_seed(3)
    ours = mce.flowedit(pipe, im, "a cat", "a dog")
    assert torch.allclose(ours, theirs, atol=1e-5)
    assert (ours - pipe._pack_latents(x, *x.shape)).abs().max() > 1e-2


def test_filter_matches_upstream() -> None:
    gaps = torch.rand(40, generator=torch.Generator().manual_seed(0)).tolist()
    rows = ref.filter_positions([v for g in gaps for v in (g, 0)], 0.9)
    kept = mce.select_pairs(gaps, 0.9)
    assert [r for i in kept for r in (2 * i, 2 * i + 1)] == rows
    assert len(kept) == 32


def test_run_with_flowedit_filter_and_reload(schnell_dir: Path, dev_dir: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mce, "background_gaps", lambda pairs, bgs, *_: [0.1, 0.9, 0.2][: len(pairs)])
    out = tmp_path / "o"
    done = run_spec(_spec(
        schnell_dir, out, flowedit_model=str(dev_dir), filter_ratio=0.9, init_lambda=0.2, epochs=4, stop_at=[2, 1]
    ))
    assert done.metrics["n_pairs"] == 2
    assert done.metrics["n_rows_trained"] == 4 + 4 + 2
    assert 0 < done.metrics["pruned_share_ff"] < 1
    assert not (out / "edited.safetensors").exists()
    layers = json.loads((out / "hook_config.json").read_text())["layers"]

    base, edited = _reload(schnell_dir), load_eval_backbone(schnell_dir, delta_dir=out, dtype="float32", device="cpu")
    x = torch.randn(1, 16, 16, generator=torch.Generator().manual_seed(0))
    t = torch.tensor(800.0)
    with torch.no_grad():
        got = edited.predict(x, t, edited.encode(["a cat"]))
        assert (got - base.predict(x, t, base.encode(["a cat"]))).abs().max() > 1e-4
        # upstream's own inference: lambda > 0 applied by its hooks
        from safetensors.torch import load_file

        masks = load_file(out / "hook_tensors.safetensors")
        hooks = [ref.Hooker(base.transformer, k, masking="continues2binary") for k in ("ff", "norm")]
        for lamb, name in zip([*hooks[0].lambs, *hooks[1].lambs], layers):
            lamb.copy_(masks[name] * 2 - 1)
        assert torch.allclose(got, base.predict(x, t, base.encode(["a cat"])), atol=1e-6)
    assert edited.sample(["a cat"], [1], steps=2, guidance_scale=0.0, size=SIZE)[0].size == (SIZE, SIZE)


def test_released_masks_load(schnell_dir: Path, tmp_path: Path) -> None:
    layers = mce.gated_layers(_reload(schnell_dir).transformer)
    lambs = [torch.randn(getattr(m, "proj", m).out_features).bfloat16() for m in layers.values()]
    torch.save(lambs[:4], tmp_path / "ff.pt")
    torch.save(lambs[4:], tmp_path / "norm.pt")
    done = run_spec(_spec(schnell_dir, tmp_path / "o", pretrained_path=str(tmp_path)))
    assert done.metrics["pruned_share_ff"] == pytest.approx(float((torch.cat(lambs[:4]) <= 0).float().mean()))


def test_bad_prompts_are_refused(schnell_dir: Path, tmp_path: Path) -> None:
    spec = _spec(schnell_dir, tmp_path / "o")
    hp = mce.HParams(**spec.hparams)
    for change, match in (({"anchor": ""}, "neutral"), ({"preserve": KEEP[:1]}, "keep prompt")):
        with pytest.raises(ValueError, match=match):
            mce._erase_prompts(spec.model_copy(update=change), hp)
