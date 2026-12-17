# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests for GLoCE against the authors' functions (``tests/reference/gloce_reference.py``)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import torch
from diffusers import PNDMScheduler
from safetensors.torch import load_file

from ceu.methods import gloce
from ceu.registry import load_registry
from ceu.runner import run as run_spec
from ceu.spec import Done, RunSpec
from reference import gloce_reference as ref

TARGETS = ["cat", "red car"]
POOL = ["Dog", "tree", "house", "a cat"]
HP = {
    "update_rank": 3, "degen_rank": 2, "st_timestep": 1, "end_timestep": 4, "n_generation_per_concept": 2,
    "gate_concept": "thing", "prompt_template": "a photo of {}", "eta": 2.0,
}  # fmt: skip


@pytest.fixture()
def bb16(fresh_tiny_bb):
    """16x16 latents, so that the smallest attention map is 8x8 as in SD 1.4 and upstream's pooling applies unchanged."""
    fresh_tiny_bb.unet.register_to_config(sample_size=16)
    return fresh_tiny_bb


def _spec(tiny_dir: Path, out: Path, **kw) -> RunSpec:
    return RunSpec.model_validate(
        {
            "method": "gloce", "backbone": {"id": "tiny-sd", "path": str(tiny_dir)}, "device": "cpu", "out_dir": str(out),
            "erase": TARGETS, "anchor": "box", "preserve": POOL, "seed": 33, "hparams": HP, **kw,
        }  # fmt: skip
    )


def _reference(bb) -> list[dict]:
    """The authors' checkpoints for both targets, from the unedited model."""
    hp = gloce.HParams(**HP)
    encode, modules = (lambda p: bb.encode(p).tokens), gloce.target_modules(bb.unet)
    full = lambda w: hp.prompt_template.replace("{}", w)  # noqa: E731
    return [
        ref.train(
            bb.unet, modules, encode, full(t), full("box"), full("thing"),
            [full(w) for w in ref.select_anchor_words(encode, hp.prompt_template, t, POOL, hp.n_anchor_concepts)],
            gate_rank=hp.gate_rank, update_rank=hp.update_rank, degen_rank=hp.degen_rank, thresh=hp.thresh,
            st_timestep=hp.st_timestep, end_timestep=hp.end_timestep, n_generation=hp.n_generation_per_concept,
        )  # fmt: skip
        for t in TARGETS
    ]


def test_parameters_match_the_authors_training(bb16, tiny_dir: Path, tmp_path: Path) -> None:
    want = _reference(bb16)
    spec = _spec(tiny_dir, tmp_path / "x")
    got = gloce.run(bb16, spec, gloce.HParams(**HP), logging.getLogger("t"))["lora_state_dict"]
    assert {k.rsplit(".", 1)[0] for k in got} == set(gloce.target_modules(bb16.unet))
    for i, ckpt in enumerate(want):
        for name, p in ckpt.items():
            mine = {k: got[f"{name}.{k}"][i] for k in p}
            for k in ("bias", "debias", "select_mean_diff", "imp_center", "imp_slope"):
                assert torch.allclose(mine[k].flatten(), p[k].flatten(), rtol=1e-4, atol=1e-6), (name, k)
            # Singular vectors have no sign: compare the products that are used.
            for a, b in (("lora_degen", "lora_update"), ("select_weight", "select_weight")):
                x, y = mine[a] @ mine[b].T, p[a].reshape(mine[a].shape) @ p[b].reshape(mine[b].shape).T
                assert torch.allclose(x, y, atol=1e-4), (name, a)


def test_running_sums_equal_the_stacked_activations(bb16) -> None:
    bb, hp = bb16, gloce.HParams(**HP)
    modules = gloce.target_modules(bb.unet)
    kept: dict[str, list] = {n: [] for n in modules}
    ref._get_registered_buffer(
        bb.unet, modules, lambda p: bb.encode(p).tokens, ["a cat"],
        lambda n, b: ref.register_sum_hook(b, hp.st_timestep, hp.end_timestep, kept[n]), ref._sum_buf, 2, hp.end_timestep,
    )  # fmt: skip
    for name, (mean, cov) in gloce.concept_statistics(bb, "a cat", hp).items():
        stacked = torch.cat(kept[name]).double()
        s = 8 if "mid" in name else 16
        assert stacked.shape[0] == 2 * 3 * sum(side**2 for side in (s, s // 2, s // 4, s // 8))
        want = torch.cov(stacked.T, correction=0)
        rounding = 1e-6 * float((stacked.T @ stacked / len(stacked)).abs().max())  # float32, as upstream
        assert torch.allclose(mean[0].double(), stacked.mean(dim=0), atol=1e-6)
        assert torch.allclose(cov.double(), want, rtol=0, atol=rounding)


def _sample_latents(bb, steps: int) -> list[torch.Tensor]:
    """Two images in a row: upstream's call counter has to start again for the second one."""
    cond, uncond = bb.encode(["a cat"]), bb.encode([""])
    out = []
    for seed in (0, 1):
        sched = PNDMScheduler.from_config(bb.scheduler.config)
        sched.set_timesteps(steps)
        x = torch.randn((1, 4, 16, 16), generator=torch.Generator().manual_seed(seed))
        for t in sched.timesteps:
            x = sched.step(bb.predict_cfg(x, t, cond, uncond, 7.5), t, x).prev_sample
        out.append(x)
    return out


@pytest.mark.parametrize("st_step", [0, 5])
def test_sampling_matches_the_authors_layer_at_50_steps(bb16, st_step: int) -> None:
    bb = bb16
    ckpts = _reference(bb)
    for c in ckpts:
        for p in c.values():  # a soft, half-open gate, so that the comparison also covers the blending
            p["imp_center"], p["imp_slope"] = torch.tensor(0.1), torch.tensor(5.0)
    shape = lambda k, v: v if k.startswith("lora") else v[0] if k == "select_weight" else v.flatten().squeeze(0) if k.startswith("imp") else v.flatten()  # noqa: E731
    tensors = {f"{n}.{k}": torch.stack([shape(k, c[n][k]) for c in ckpts]) for n, p in ckpts[0].items() for k in p}
    base = _sample_latents(bb, 50)
    gloce.attach(bb, {"eta": 2.0, "st_timestep": st_step}, tensors)
    mine = _sample_latents(bb, 50)
    for h in bb._gloce_handles:
        h.remove()
    for n, m in gloce.target_modules(bb.unet).items():
        ref.GLoCELayerOutProp(m, [c[n] for c in ckpts], eta=2.0, st_step=st_step)
    with torch.no_grad():
        theirs = _sample_latents(bb, 50)
    for a, b, c in zip(mine, theirs, base):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)
        assert (a - c).abs().max() > 1e-2


def test_half_precision_model_keeps_a_float32_gate() -> None:
    torch.manual_seed(0)
    y, d = torch.randn(2, 9, 16).bfloat16(), 16
    p = {k: torch.randn(3, d, 2) for k in ("lora_update", "lora_degen", "select_weight")}
    p |= {k: torch.randn(3, d) for k in ("bias", "debias", "select_mean_diff")}
    p |= {"imp_center": torch.tensor([0.3001, 0.4, 0.5]), "imp_slope": torch.full((3,), 3063.0)}
    out = gloce.gated_output(y, p, 1.0, torch.ones(1, 1, 1))
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, gloce.gated_output(y.float(), p, 1.0, torch.ones(1, 1, 1)).bfloat16())


def test_start_step_maps_to_the_same_noise_level(tiny_bb) -> None:
    def first_active(steps: int, st_step: int) -> int:
        sched = PNDMScheduler.from_config(tiny_bb.scheduler.config)
        sched.set_timesteps(steps)
        return next(i for i, t in enumerate(sched.timesteps) if t <= gloce.first_active_timestep(st_step))

    assert first_active(50, 0) == 0
    assert [first_active(50, s) for s in range(3, 50)] == list(range(3, 50))  # upstream: active from call st_step
    assert (first_active(30, 0), first_active(30, 5)) == (0, 3)


def test_runner_exports_adapter_and_keeps_base_frozen(tiny_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run_gloce"
    done = run_spec(_spec(tiny_dir, out_dir))
    assert done.status == "ok" and Done.model_validate_json((out_dir / "DONE.json").read_text()).status == "ok"
    tensors = load_file(str(out_dir / "lora_adapter" / "adapter_model.safetensors"))
    assert all(v.shape[0] == len(TARGETS) for v in tensors.values())
    cfg = json.loads((out_dir / "lora_adapter" / "adapter_config.json").read_text())
    assert cfg["method"] == "gloce" and all("cat" not in a for a in cfg["anchors"][0])
    assert not (out_dir / "edited.safetensors").exists()
    assert done.metrics["max_frozen_abs_diff"] == 0.0 and done.metrics["n_gloce_layers"] > 0


def test_invalid_inputs_are_refused(tiny_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one anchor"):
        run_spec(_spec(tiny_dir, tmp_path / "a", anchor=""))
    with pytest.raises(ValueError, match="preserve concepts"):
        run_spec(_spec(tiny_dir, tmp_path / "b", preserve=["a cat", "dog"]))


def test_yaml_defaults_are_the_hparams_defaults() -> None:
    entry = load_registry(Path(__file__).resolve().parents[1] / "methods")["gloce"]
    assert entry.hparam_defaults == gloce.HParams().model_dump()
    assert gloce.HParams(**entry.presets["artist_sd14"]).gate_concept == "famous artist"
