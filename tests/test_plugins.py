# MIT License — Copyright (c) 2026 CEUniverse authors
"""Third-party plugin discovery, execution and reload, plus backbone-support enforcement."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ceu.cli import main
from ceu.eval.generate import load_eval_backbone
from ceu.registry import default_registry_dir, get_method_module, load_registry
from ceu.runner import run
from ceu.spec import RunSpec

_PLUGIN = '''
import torch
from pydantic import BaseModel

CAPS = {"multi_erase": False, "preserve": False, "anchor": False}
FAMILIES = {"sd_unet"}
PRESETS = {"strong": {"scale": 3.0}}

class HParams(BaseModel):
    scale: float = 2.0

def attach(backbone, cfg, tensors):
    bias = tensors["bias"]
    backbone.unet.register_forward_hook(lambda m, a, out: type(out)(sample=out.sample + cfg["scale"] * bias))

def run(backbone, spec, hparams, log):
    cfg, tensors = {"scale": hparams.scale}, {"bias": torch.ones(1)}
    attach(backbone, cfg, tensors)
    name = next(iter(backbone.parameters("text_kv")))
    backbone.parameters("text_kv")[name].data.mul_(1.5)
    return {"edited": [name], "hook_config": cfg, "hook_tensors": tensors}
'''


@pytest.fixture()
def plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    site = tmp_path / "site"
    info = site / "ceu_demo-0.1.dist-info"
    info.mkdir(parents=True)
    (site / "ceu_demo_method.py").write_text(_PLUGIN)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: ceu-demo\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text("[ceu.methods]\ndemo = ceu_demo_method\nuce = ceu_demo_method\n")
    monkeypatch.syspath_prepend(str(site))
    return "demo"


def _spec(method: str, base: Path, out: Path, **kw) -> RunSpec:
    return RunSpec.model_validate(
        {"method": method, "backbone": {"id": "tiny", "path": str(base)}, "erase": ["cat"], "device": "cpu", "out_dir": str(out), **kw}
    )


def test_plugin_runs_and_reloads_like_a_builtin(plugin, tiny_dir, tiny_flux_dir, tmp_path, capsys) -> None:
    out = tmp_path / "run"
    run(_spec(plugin, tiny_dir, out, preset="strong"))
    assert json.loads((out / "hook_config.json").read_text()) == {"scale": 3.0, "method": "demo"}

    bb = load_eval_backbone(tiny_dir, delta_dir=out, dtype="float32", device="cpu")
    weights_only = load_eval_backbone(tiny_dir, dtype="float32", device="cpu")
    weights_only.load_delta(out)
    x, t = torch.zeros(1, 4, 8, 8), torch.tensor([10])
    a = bb.predict(x, t, bb.encode(["cat"]))
    b = weights_only.predict(x, t, weights_only.encode(["cat"]))
    assert torch.allclose(a, b + 3.0, atol=1e-5)  # both the delta and the hook were restored

    with pytest.raises(ValueError, match="does not support backbone family"):
        run(_spec(plugin, tiny_flux_dir, tmp_path / "flux"))
    assert main(["registry", "list"]) == 0
    assert json.loads(capsys.readouterr().out)["plugins"]["demo"] == "ceu_demo_method"


def test_plugin_cannot_shadow_builtin(plugin) -> None:
    assert get_method_module("uce").__name__ == "ceu.methods.uce"


def test_unsupported_backbone_rejected_before_any_output(tiny_flux_dir, tiny_dir, tmp_path) -> None:
    for method, base in (("diff_quickfix", tiny_flux_dir), ("hirm", tiny_flux_dir), ("mosaic", tiny_dir)):
        with pytest.raises(ValueError, match="does not support backbone family"):
            run(_spec(method, base, tmp_path / method))
    assert not list(tmp_path.iterdir())


def test_manifests_agree_with_code() -> None:
    for method_id, entry in load_registry(default_registry_dir()).items():
        mod = get_method_module(method_id)
        assert entry.accepts == mod.CAPS, method_id
        defaults = mod.HParams().model_dump(mode="json")
        assert {k: defaults.get(k) for k in entry.hparam_defaults} == entry.hparam_defaults, method_id
        for preset in entry.presets.values():
            mod.HParams(**preset)


def test_registry_ignores_unrelated_methods_dir_in_cwd(tmp_path, monkeypatch) -> None:
    (tmp_path / "methods").mkdir()
    (tmp_path / "methods" / "x.yaml").write_text("foo: 1")
    monkeypatch.chdir(tmp_path)
    assert len(load_registry(default_registry_dir())) == 52
