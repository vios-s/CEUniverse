# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline CPU checks for Tier A reproduction specifications and worker partitions."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from ceu.registry import get_method_module, load_registry

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tier_a():
    path = REPO_ROOT / "scripts" / "eval" / "paper_baselines_tier_a.py"
    spec = importlib.util.spec_from_file_location("paper_baselines_tier_a", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_gpu_repro_tier_a():
    path = REPO_ROOT / "scripts" / "eval" / "gpu_repro_tier_a.py"
    spec = importlib.util.spec_from_file_location("gpu_repro_tier_a", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gpu_repro_tier_a_summary_assembly_from_cached_tasks(tmp_path: Path) -> None:
    ta = _load_tier_a()
    runner = _load_gpu_repro_tier_a()
    reg = load_registry(REPO_ROOT / "methods")

    method_id = "eap"
    for t_cfg in ta.TIER_A_SPECS[method_id]["tasks"]:
        t_dir = tmp_path / method_id / t_cfg["task"]
        t_dir.mkdir(parents=True, exist_ok=True)
        (t_dir / "TASK_SUMMARY.json").write_text(
            json.dumps({"method": method_id, "task": t_cfg["task"], "coco": {"clip_score_mean": 26.0}}),
            encoding="utf-8",
        )

    summary = runner.run_method_tier_a(
        method_id,
        tmp_path,
        reg,
        None,
        None,
        tmp_path / "_base_sd14" / "coco1k_fid_stats.npz",
        steps=30,
    )
    out_file = tmp_path / method_id / "REPRO_SUMMARY.json"
    assert out_file.is_file()
    assert set(summary["tasks"].keys()) == {t["task"] for t in ta.TIER_A_SPECS[method_id]["tasks"]}
    assert isinstance(summary["device"], dict)


def test_tier_a_specs_cover_the_sd_methods_and_validate_hparams() -> None:
    ta = _load_tier_a()
    reg = load_registry(REPO_ROOT / "methods")

    expected = {
        k
        for k in reg
        if k not in {"speed", "trce_stage1", "esd", "eraseanything", "mosaic", "mce"}
    }
    assert len(expected) == 40
    assert set(ta.TIER_A_SPECS.keys()) == expected

    seen_in_workers: list[str] = []
    for worker_methods in ta.WORKER_PARTITIONS.values():
        seen_in_workers.extend(worker_methods)
    assert len(seen_in_workers) == 40
    assert set(seen_in_workers) == expected

    for method_id, entry in ta.TIER_A_SPECS.items():
        mod = get_method_module(method_id)
        tasks = entry["tasks"]
        assert len(tasks) >= 1
        for t_cfg in tasks:
            t_name = t_cfg["task"]
            assert t_name in ta.TASK_DEFS
            hp = mod.HParams(**t_cfg["hparams"])
            assert hp is not None


def test_flux_repro_specs_validate_against_method_hparams() -> None:
    path = REPO_ROOT / "scripts" / "eval" / "gpu_repro_flux.py"
    spec = importlib.util.spec_from_file_location("gpu_repro_flux", path)
    assert spec is not None and spec.loader is not None
    flux = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flux)

    expected = {"uce", "rece", "speed", "esd", "eraseflow", "eraseanything", "mce"}
    assert set(flux.FLUX_SPECS.keys()) == expected
    for method_id, entry in flux.FLUX_SPECS.items():
        mod = get_method_module(method_id)
        for t_cfg in entry["tasks"]:
            assert t_cfg["task"] in flux.FLUX_TASK_DEFS
            hp = mod.HParams(**t_cfg["hparams"])
            assert hp is not None


def test_baseline_folder_depends_on_the_sampler(monkeypatch) -> None:
    runner = _load_gpu_repro_tier_a()
    default = runner.base_dir_name(30)
    assert default == f"_base_{runner.BACKBONE_ID}"
    monkeypatch.setattr(runner, "SAMPLER", "ddim")
    assert len({default, runner.base_dir_name(30), runner.base_dir_name(50)}) == 3
