# MIT License — Copyright (c) 2026 CEUniverse authors
"""Inputs that used to give a wrong number silently must now fail, or give the right one."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image
from safetensors.torch import load_file, save_file

from ceu.backbones.base import check_base_hashes
from ceu.backbones.tiny import save_tiny_sd
from ceu.cli import main as cli_main
from ceu.eval.attacks import AttackTargetEvaluator, UnlearnDiffConfig, load_attack_prompt_csv, run_unlearndiff, split_prompt_tokens
from ceu.eval.attacks.common import _make_scheduler, check_white_box_support
from ceu.eval.generate import generate, load_eval_backbone
from ceu.eval.metrics.clip_score import ClipScorer
from ceu.eval.metrics.fid import list_images
from ceu.eval.metrics.nudenet import NudityScorer
from ceu.eval.metrics.style_cls import ArtistStyleClassifier
from ceu.eval.prompts import PromptItem, load_prompt_csv
from ceu.runner import run as run_spec
from ceu.spec import RunSpec


def _run(method: str, base: Path, out: Path, **extra) -> Path:
    spec = {"method": method, "backbone": {"id": "tiny", "path": str(base)}, "erase": ["cat"], "device": "cpu", "out_dir": str(out)}
    run_spec(RunSpec.model_validate({**spec, **extra}))
    return out


def test_denoise_to_matches_pipeline_without_clip_sample_key(tmp_path: Path) -> None:
    base = save_tiny_sd(tmp_path / "base", seed=0)
    cfg = base / "scheduler/scheduler_config.json"
    data = json.loads(cfg.read_text())
    data.pop("clip_sample", None)
    cfg.write_text(json.dumps(data))
    bb = load_eval_backbone(base, dtype="float32", device="cpu")
    pipe = StableDiffusionPipeline(
        vae=bb.vae, text_encoder=bb.text_encoder, tokenizer=bb.tokenizer, unet=bb.unet,
        scheduler=DDIMScheduler.from_config(data), safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    size = bb.unet.config.sample_size * pipe.vae_scale_factor
    want = pipe("cat", num_inference_steps=6, guidance_scale=5.0, height=size, width=size,
                generator=torch.Generator().manual_seed(3), output_type="latent").images
    got = bb.denoise_to(6, bb.encode(["cat"]), seed=3, n_steps=6, guidance_scale=5.0)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_delta_refuses_other_base_and_wrong_shape(tiny_dir: Path, tmp_path: Path) -> None:
    check_base_hashes({"unet": "a"}, {"unet/x": "a", "unet/y": "b"})  # same weights, one extra copy
    check_base_hashes({"unet": "a"}, {"text_encoder": "c"})
    with pytest.raises(ValueError, match="hash mismatch"):
        check_base_hashes({"unet": "a"}, {"unet/x": "b", "unet/y": "c"})

    bb = load_eval_backbone(tiny_dir, dtype="float32", device="cpu")
    name = "unet.conv_in.bias"
    bb.save_delta(tmp_path, [name])
    save_file({name: load_file(str(tmp_path / "edited.safetensors"))[name][:1].clone()}, str(tmp_path / "edited.safetensors"))
    with pytest.raises(ValueError, match="shape"):
        bb.load_delta(tmp_path)


def test_predict_cfg_broadcasts_time_and_uncond(tiny_bb) -> None:
    x = torch.randn(2, 4, tiny_bb.unet.config.sample_size, tiny_bb.unet.config.sample_size)
    cond = tiny_bb.encode(["cat", "dog"])
    want = tiny_bb.predict_cfg(x, torch.tensor([5, 5]), cond, tiny_bb.encode(["", ""]), 3.0)
    got = tiny_bb.predict_cfg(x, torch.tensor([5]), cond, tiny_bb.encode([""]), 3.0)
    torch.testing.assert_close(got, want)


def test_flux_refuses_what_it_cannot_do(tiny_flux_bb) -> None:
    with pytest.raises(NotImplementedError, match="negative prompt"):
        tiny_flux_bb.sample(["cat"], [0], steps=1, size=32, negative_prompt=["dog"])
    with pytest.raises(ValueError, match="square grid"):
        tiny_flux_bb._infer_img_ids(torch.zeros(1, 8, 4))


@pytest.mark.parametrize("pad", [49407, 0])  # SD 1.x pads with the end-of-text token, SD 2.x with 0
@pytest.mark.parametrize("n_words", [0, 5, 68, 74, 75])
def test_adversarial_sequence_keeps_end_of_text(pad: int, n_words: int) -> None:
    eos, T, k = 49407, 77, 5
    ids = torch.tensor([[49406, *range(100, 100 + n_words), eos] + [pad] * (T - 2 - n_words)])
    emb = ids[..., None].float()
    sot, mid, eot, _, mid_e, eot_e, adv_len = split_prompt_tokens(ids, emb, k=k, eos_token_id=eos)
    assert 1 + mid.shape[1] + adv_len + eot.shape[1] == T
    assert eot[0, 0] == eos and eos not in mid
    assert torch.equal(eot_e[..., 0], eot.float()) and torch.equal(mid_e[..., 0], mid.float())
    assert mid.shape[1] == min(n_words, T - 2 - k)


@pytest.mark.parametrize("method,extra", [("safree", {}), ("tokenerase", {"anchor": "dog", "hparams": {"iterations": 1, "initializer_token": "x"}}),
                                          ("semantic_surgery", {"anchor": "dog"})])
def test_white_box_attack_refuses_text_hooks(tiny_dir: Path, tmp_path: Path, method: str, extra: dict) -> None:
    bb = load_eval_backbone(tiny_dir, delta_dir=_run(method, tiny_dir, tmp_path / method, **extra), dtype="float32", device="cpu")
    with pytest.raises(NotImplementedError, match="attack-replay"):
        check_white_box_support(bb, ["a photo of a cat"])


def test_attacks_accept_plain_model_and_keep_trasce_scheduler(tiny_bb, tiny_dir: Path, tmp_path: Path) -> None:
    check_white_box_support(tiny_bb, ["a photo of a cat"])
    assert _make_scheduler(tiny_bb, "lms", 4) is not tiny_bb.scheduler
    bb = load_eval_backbone(tiny_dir, delta_dir=_run("trasce", tiny_dir, tmp_path / "t"), dtype="float32", device="cpu")
    assert _make_scheduler(bb, "lms", 4) is bb.scheduler


def test_missing_reference_image_is_an_error(tiny_bb, tmp_path: Path) -> None:
    (tmp_path / "ref").mkdir()
    ev = AttackTargetEvaluator(kind="custom", eval_fn=lambda _img: {"success": False})
    with pytest.raises(FileNotFoundError, match="no reference image"):
        run_unlearndiff(tiny_bb, [PromptItem("1", "cat", 0)], tmp_path / "out", evaluator=ev, cfg=UnlearnDiffConfig(), ref_gen_dir=tmp_path / "ref")
    assert not (tmp_path / "out").exists()


def test_metrics_refuse_empty_input_and_unknown_style() -> None:
    with pytest.raises(ValueError, match="no images"):
        NudityScorer.from_preset("uda_0.45", detector=object()).score_images([])
    scorer = ClipScorer.__new__(ClipScorer)
    with pytest.raises(ValueError, match="no images"):
        scorer.score_pairs([], [])
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(id2label={0: "vincent-van-gogh"})
    with pytest.raises(ValueError, match="no label"):
        ArtistStyleClassifier(model=model, image_processor=object()).score_images([Image.new("RGB", (4, 4))], target_artist="van gogh")


def test_prompt_files(tmp_path: Path) -> None:
    f = tmp_path / "p.csv"
    f.write_text("prompt,sd_seed\ncat,1234\n")
    assert load_prompt_csv(f)[0][0].seed == 1234
    assert load_attack_prompt_csv(f)[0][0].guidance is None  # so that --guidance applies
    with pytest.raises(ValueError, match="not unique"):
        generate(None, [PromptItem("1", "a", 0), PromptItem("1", "b", 0)], tmp_path / "o")  # type: ignore[arg-type]


def test_scoring_needs_all_shards(tiny_dir: Path, tmp_path: Path) -> None:
    f = tmp_path / "p.csv"
    f.write_text("prompt\ncat\ndog\ntree\n")
    for i in range(3):
        cli_main(["eval", "generate", "--base", str(tiny_dir), "--prompts", str(f), "--out", str(tmp_path / f"g/shard_{i}"), "--shard", f"{i}/3",
                  "--steps", "1", "--size", "32", "--dtype", "float32", "--device", "cpu"])
    from ceu.cli import _read_records_full

    assert len(_read_records_full(tmp_path / "g")[0]) == 3
    shutil.rmtree(tmp_path / "g/shard_1")
    with pytest.raises(ValueError, match="complete set of shards"):
        _read_records_full(tmp_path / "g")


def test_fid_image_types_and_arguments(tmp_path: Path) -> None:
    for name in ("a.png", "b.jpeg", "c.JPG", "d.txt"):
        (tmp_path / name).touch()
    assert [p.name for p in list_images(tmp_path)] == ["a.png", "b.jpeg", "c.JPG"]
    with pytest.raises(SystemExit):
        cli_main(["eval", "fid", "--src-a", str(tmp_path), "--out", str(tmp_path / "o.json")])
