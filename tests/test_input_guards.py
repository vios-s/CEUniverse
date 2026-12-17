# MIT License — Copyright (c) 2026 CEUniverse authors
"""RunSpec inputs are used or rejected, never dropped, and shipped example configs are valid."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ceu.backbones.tiny import save_tiny_sd
from ceu.eval.generate import load_eval_backbone
from ceu.manifest import git_info
from ceu.methods.mce import select_pairs
from ceu.registry import get_method_entry, get_method_module
from ceu.runner import _check_caps, resolve_hparams
from ceu.runner import run as run_spec
from ceu.spec import RunSpec, load_run_spec

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.json"))


def _spec(method: str, base: Path | str, out: Path | str, **extra) -> RunSpec:
    data = {"method": method, "backbone": {"id": "tiny", "path": str(base)}, "erase": ["cat"], "device": "cpu", "out_dir": str(out)}
    return RunSpec.model_validate({**data, **extra})


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_example_configs_are_valid(path: Path) -> None:
    spec = load_run_spec(path)
    module = get_method_module(spec.method)
    _check_caps(spec, module.CAPS)
    resolve_hparams(spec, module)


def test_misspelled_hparam_is_rejected_before_anything_is_written(tiny_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="iteratons"):
        run_spec(_spec("receler", tiny_dir, tmp_path / "out", hparams={"iteratons": 3}))
    assert not list(tmp_path.glob("out*"))


def test_one_anchor_methods_reject_several() -> None:
    assert _spec("sage", "b", "o", anchor=["dog", "dog "]).single_anchor() == "dog"
    assert _spec("sage", "b", "o", anchor=[]).single_anchor() == ""
    with pytest.raises(ValueError, match="one anchor"):
        _spec("sage", "b", "o", erase=["cat", "car"], anchor=["dog", "sky"]).single_anchor()
    with pytest.raises(ValueError, match="anchor"):  # TICoE has no anchor at all
        _check_caps(_spec("ticoe", "b", "o", anchor="dog"), get_method_module("ticoe").CAPS)


def test_sld_values_need_the_custom_preset() -> None:
    module = get_method_module("sld")
    for name in ("weak", "medium", "strong", "max"):
        resolve_hparams(_spec("sld", "b", "o", preset=name), module)
    with pytest.raises(ValueError, match="custom"):
        resolve_hparams(_spec("sld", "b", "o", preset="strong", hparams={"sld_warmup_steps": 3}), module)


def test_hook_run_refuses_other_base(tiny_dir: Path, tmp_path: Path) -> None:
    run_spec(_spec("sld", tiny_dir, tmp_path / "sld"))
    other = save_tiny_sd(tmp_path / "other", seed=7)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_eval_backbone(other, delta_dir=tmp_path / "sld", dtype="float32", device="cpu")
    load_eval_backbone(other, delta_dir=tmp_path / "sld", dtype="float32", device="cpu", strict_base=False)


def test_rece_saves_the_keys_its_uce_start_edited(tiny_dir: Path, tmp_path: Path) -> None:
    run_spec(_spec("uce", tiny_dir, tmp_path / "uce"))
    for name, hp in (("run", {}), ("load", {"uce_init": str(tmp_path / "uce")})):
        out = tmp_path / name
        run_spec(_spec("rece", tiny_dir, out, hparams={"with_to_k": False, "epochs": 1, **hp}))
        bb = load_eval_backbone(tiny_dir, delta_dir=out, dtype="float32", device="cpu")
        base = load_eval_backbone(tiny_dir, dtype="float32", device="cpu")
        params = base.parameters("all")
        changed = {k for k, p in bb.parameters("all").items() if not torch.equal(p, params[k])}
        assert any("to_k" in k for k in changed) and any("to_v" in k for k in changed)


def test_half_precision_training(tiny_dir: Path, tmp_path: Path) -> None:
    short = {
        "care": {"iterations": 1, "ddim_steps": 3, "gallery_sampling_steps": 2, "num_gallery_images": 1, "iti_rounds": 1, "iti_erase_steps": 1, "ti_steps": 1,
                 "initializer_prompt": "x"},
        "salun": {"num_forget_images": 1, "num_remain_images": 1, "image_size": 32, "data_sampling_steps": 2, "epochs": 1},
        "safetydpo": {"steps": 1, "ddim_steps": 3},
        "cpe": {"iterations": 1, "num_stages": 1, "max_anchor_pool": 4},
        "receler": {"iterations": 1, "ddim_steps": 3, "advrs_iters": 1},
    }
    for method, hp in short.items():
        fields = get_method_module(method).HParams.model_fields
        spec = _spec(method, tiny_dir, tmp_path / method, hparams={k: v for k, v in hp.items() if k in fields},
                     backbone={"id": "tiny", "path": str(tiny_dir), "dtype": "bfloat16"})
        assert run_spec(spec).status == "ok", method


def test_tensor_metrics_and_missing_git(tiny_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import BaseModel

    class HParams(BaseModel):
        pass

    def run(backbone, spec, hp, log):
        return {"edited": [next(iter(backbone.parameters("text_kv")))], "metrics": {"a": np.float32(1.5), "b": torch.ones(2)}}

    monkeypatch.setenv("PATH", "")
    assert git_info(Path(__file__).parents[1])["sha"] is None
    module = SimpleNamespace(CAPS={}, HParams=HParams, run=run)
    done = run_spec(_spec("mine", tiny_dir, tmp_path / "m"), method_module=module)
    assert json.loads((tmp_path / "m/DONE.json").read_text())["metrics"] == done.metrics == {"a": 1.5, "b": [1.0, 1.0]}


def test_mce_keeps_a_single_pair() -> None:
    assert select_pairs([0.5], 0.9) == [0]


def test_generate_reads_seed_column_and_names_unused_guidance(tiny_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from ceu.cli import main

    (tmp_path / "p.csv").write_text("prompt,seed,evaluation_guidance\na cat,1234,2.5\n")
    args = ["eval", "generate", "--base", str(tiny_dir), "--prompts", str(tmp_path / "p.csv"), "--out", str(tmp_path / "o"), "--steps", "1", "--size", "32", "--device", "cpu", "--dtype", "float32"]
    assert main(args) in (0, None)
    assert json.loads((tmp_path / "o/records.jsonl").read_text())["seed"] == 1234
    assert "guidance" in capsys.readouterr().err


def test_missing_preset_file_says_where_to_get_it(tiny_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    preset = next(k for k, v in get_method_entry("speed").presets.items() if v.get("retain_csv"))
    with pytest.raises(FileNotFoundError) as err:
        run_spec(_spec("speed", tiny_dir, tmp_path / "out", preset=preset))
    assert "github.com/Ouxiang-Li/SPEED" in err.value.__notes__[0]
