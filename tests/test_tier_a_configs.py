# MIT License — Copyright (c) 2026 CEUniverse authors
"""Offline CPU checks for Tier A reproduction specifications and worker partitions."""
from __future__ import annotations

import importlib.util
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


def test_tier_a_specs_cover_all_40_methods_and_validate_hparams() -> None:
    ta = _load_tier_a()
    reg = load_registry(REPO_ROOT / "methods")

    expected = {
        k
        for k in reg
        if k not in {"uce", "rece", "speed", "trce_stage1", "esd", "eraseanything", "mosaic"}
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
