# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU tests of EraseAnything against the authors' functions (tests/reference/eraseanything_reference.py)."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ceu.methods import eraseanything as ea
from ceu.ops.lora import attach_peft_lora, extract_peft_lora_artifacts
from ceu.runner import run as run_spec
from ceu.spec import RunSpec
from reference import eraseanything_reference as ref

PROMPT, ANCHOR, KEYWORD = "a cat with a red hat", "a dog", "cat"
TASK = {"prompt": PROMPT, "anchor": ANCHOR, "keyword": KEYWORD, "synonyms": ["kitty"], "irrelevant": ["tree", "car", "sky"]}


@pytest.fixture()
def image_dir(tmp_path: Path) -> Path:
    d = tmp_path / "images"
    d.mkdir()
    pixels = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(d / "0.png")
    return d


@pytest.fixture()
def flux64(fresh_tiny_flux_bb):
    """float64 keeps rounding (7e-6 of the weight movement) below the effect of the wrong teacher (2e-4)."""
    bb = fresh_tiny_flux_bb
    for mod in (bb.transformer, bb.vae, *bb.text_encoders()):
        mod.double()
    bb.dtype = torch.float64
    torch.set_default_dtype(torch.float64)
    yield bb
    torch.set_default_dtype(torch.float32)


def test_losses_match_the_authors_functions(fresh_tiny_flux_bb) -> None:
    tok = fresh_tiny_flux_bb.tokenizer_2
    for prompt, word in [(PROMPT, KEYWORD), ("hat red a cat a with", "red hat"), ("cat dog cat", "cat")]:
        want = ref.get_word_index(prompt, word, tok, 32)
        assert ea.keyword_positions(tok, prompt, word, 32) == want and want

    torch.manual_seed(0)
    maps = [torch.rand(1, 4, 20, 20).softmax(-1) for _ in range(5)]
    idx = [2, 5, 5]
    assert torch.allclose(ea.attention_loss(maps[0], idx), ref.attention_loss(maps[0], idx))
    want = ref.calculate_steer_loss(*ref.steer_features(maps[0], maps[1], maps[2:], idx))
    assert torch.allclose(ea.contrastive_loss(maps[0], maps[1], maps[2:], idx), want, atol=1e-6)


@pytest.mark.parametrize("frozen", [False, True])
def test_training_matches_the_authors_loop(flux64, image_dir: Path, frozen: bool) -> None:
    bb, steps = flux64, 4
    hp = ea.TrainHParams(iterations=steps, frozen_teacher=frozen, gradient_checkpointing=True)
    with torch.no_grad():
        posterior = ea._image_posteriors(bb, PROMPT, image_dir, 1, 0)[0]
    peft_tr, losses = ea.train_concept_lora(bb, hp, **TASK, image_dir=image_dir, seed=3)
    assert set(losses) == {"loss_esd", "loss_attn", "loss_flow", "loss_nce"}
    got, _ = extract_peft_lora_artifacts(peft_tr)
    bb.transformer = peft_tr.unload()

    torch.manual_seed(3)
    ref_tr = attach_peft_lora(
        bb.transformer, ["attn.add_k_proj", "attn.add_q_proj"], rank=8, lora_alpha=8, init_lora_weights="gaussian"
    )
    init, _ = extract_peft_lora_artifacts(ref_tr)
    ref.reference_training(
        bb, ref_tr, posterior=posterior, prompt=PROMPT, neg_prompt=ANCHOR, key_word=KEYWORD, synonym="kitty",
        irrelevant=TASK["irrelevant"], steps=steps, seed_rng=random.Random(3), frozen=frozen,
    )
    want, _ = extract_peft_lora_artifacts(ref_tr)
    assert set(got) == set(want) and len(got) == 4  # k and q of the one dual block, A and B each
    for k in want:
        moved = (want[k] - init[k]).abs().max()
        assert moved > 1e-3
        assert (got[k] - want[k]).abs().max() < 5e-5 * moved, k


def test_runner_trains_on_base_model_images_and_exports(tiny_flux_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    spec = {
        "method": "eraseanything",
        "backbone": {"id": "tiny-flux", "path": str(tiny_flux_dir), "dtype": "float32"},
        "erase": [PROMPT], "anchor": ANCHOR, "preserve": TASK["irrelevant"],
        "seed": 61, "device": "cpu", "out_dir": str(out),
        "hparams": {"iterations": 2, "num_images": 1, "keyword": KEYWORD},
    }
    done = run_spec(RunSpec.model_validate(spec))
    assert (out / "lora_adapter" / "adapter_model.safetensors").is_file()
    assert (out / "edited.safetensors").is_file()
    assert done.metrics["n_merged_edited_keys"] == 2
    spec |= {"out_dir": str(tmp_path / "bad"), "hparams": {"keyword": "horse"}}
    with pytest.raises(ValueError, match="must occur in the training prompt"):
        run_spec(RunSpec.model_validate(spec))
