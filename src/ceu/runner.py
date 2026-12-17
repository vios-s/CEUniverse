# MIT License — Copyright (c) 2026 CEUniverse authors
"""Atomic run execution wrapper producing .partial outputs and DONE.json manifests."""
from __future__ import annotations

import json
import logging
import random
import time
import traceback
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

from ceu.backbones.base import backbone_family, load_backbone
from ceu.manifest import (
    Timer,
    commit_out_dir,
    component_hashes,
    device_info,
    git_info,
    peak_vram_gb,
    prepare_out_dir,
    sha256_file,
    sha256_json,
    versions,
)
from ceu.registry import get_method_entry, get_method_module, supported_families
from ceu.spec import Done, OutputFileInfo, RunSpec, load_run_spec


def _has_nonempty_anchor(anchor: str | list[str]) -> bool:
    if isinstance(anchor, str):
        return bool(anchor.strip())
    return any(bool(str(item).strip()) for item in anchor)


def _check_caps(spec: RunSpec, caps: dict[str, bool]) -> None:
    if len(spec.erase) > 1 and not caps.get("multi_erase", False):
        raise ValueError(
            f"method {spec.method!r} does not accept multiple erase prompts (got {len(spec.erase)})"
        )
    if spec.preserve and not caps.get("preserve", False):
        raise ValueError(
            f"method {spec.method!r} does not accept preserve prompts (got {len(spec.preserve)})"
        )
    if _has_nonempty_anchor(spec.anchor) and not caps.get("anchor", False):
        raise ValueError(f"method {spec.method!r} does not accept non-empty anchor")


def resolve_hparams(spec: RunSpec, module: Any, presets: dict[str, dict[str, Any]] | None = None) -> Any:
    """Build the method's ``HParams`` from the preset and ``spec.hparams``, rejecting names it does not have."""
    preset_vals: dict[str, Any] = {}
    if spec.preset is not None:
        if presets is None:
            presets = getattr(module, "PRESETS", None)
        if presets is None:
            entry = get_method_entry(spec.method)
            presets = entry.presets if entry is not None else None
        if presets is None or spec.preset not in presets:
            raise ValueError(f"unknown preset {spec.preset!r} for method {spec.method!r} (available: {sorted(presets or {})})")
        preset_vals = presets[spec.preset]
    values = {**preset_vals, **spec.hparams}
    fields = getattr(module.HParams, "model_fields", None)
    if fields is not None and module.HParams.model_config.get("extra") != "allow":  # pydantic drops unknown names silently
        unknown = set(values) - set(fields) - {f.alias for f in fields.values()}
        if unknown:
            raise ValueError(f"unknown hparams for method {spec.method!r}: {sorted(unknown)} (available: {sorted(fields)})")
    return module.HParams(**values)


def _seed_all(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"ceu.run.{log_path.parent.name}.{id(log_path)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def run(
    spec_or_path: RunSpec | str | Path,
    *,
    method_module: ModuleType | None = None,
    presets: dict[str, dict[str, Any]] | None = None,
) -> Done:
    """Execute a concept-erasure RunSpec atomically, returning its Done manifest."""
    spec = load_run_spec(spec_or_path) if isinstance(spec_or_path, (str, Path)) else spec_or_path
    out = Path(spec.out_dir).resolve()

    module = method_module if method_module is not None else get_method_module(spec.method)
    _check_caps(spec, module.CAPS)
    families = supported_families(spec.method, module)
    if families is not None:
        family = backbone_family(spec.backbone.path)
        if family not in families:
            raise ValueError(
                f"method {spec.method!r} does not support backbone family {family!r} (supported: {sorted(families)})"
            )

    hparams = resolve_hparams(spec, module, presets)

    work = prepare_out_dir(out)

    spec_dict = spec.model_dump(mode="json")
    spec_sha = sha256_json(spec_dict)
    (work / "spec.json").write_text(json.dumps(spec_dict, indent=2, ensure_ascii=False))

    device = ("cuda" if torch.cuda.is_available() else "cpu") if spec.device == "auto" else spec.device
    _seed_all(spec.seed, device)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    logger = _setup_logger(work / "run.log")
    timer = Timer()
    t_total_0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[2]
    ginfo = git_info(repo_root)
    dinfo = device_info(device)
    vers = versions()
    base_hashes = component_hashes(spec.backbone.path)

    try:
        with timer.phase("load"):
            logger.info("Loading backbone %s (%s) on %s", spec.backbone.id, spec.backbone.path, device)
            backbone = load_backbone(spec.backbone, device=device)
            if backbone.target_space == "v":
                warnings.warn(
                    "v-prediction checkpoint: built-in methods are only validated on epsilon-prediction SD 1.x",
                    stacklevel=2,
                )

        with timer.phase("edit_or_train"):
            logger.info("Running method %s with hparams=%s", spec.method, hparams.model_dump())
            result = module.run(backbone, spec, hparams, logger) or {}

        with timer.phase("save"):
            edited_names = result.get("edited")
            lora_sd = result.get("lora_state_dict")
            hook_cfg = result.get("hook_config")
            skip_delta = (
                edited_names is not None
                and len(edited_names) == 0
                and (hook_cfg is not None or lora_sd is not None)
            )
            if lora_sd is not None:
                lora_dir = work / "lora_adapter"
                lora_dir.mkdir(parents=True, exist_ok=True)
                lora_tensors = {
                    k: v.detach().to("cpu").contiguous().clone() for k, v in lora_sd.items()
                }
                save_file(lora_tensors, str(lora_dir / "adapter_model.safetensors"))
                lora_cfg = result.get("lora_config")
                if skip_delta:  # unmerged adapter: reload dispatches on "method"
                    lora_cfg = {**(lora_cfg or {}), "method": spec.method}
                if lora_cfg is not None:
                    (lora_dir / "adapter_config.json").write_text(
                        json.dumps(lora_cfg, indent=2, ensure_ascii=False)
                    )
                logger.info("Saved LoRA adapter (%d tensors)", len(lora_tensors))

            if hook_cfg is not None:
                hook_cfg = {**hook_cfg, "method": spec.method}
                (work / "hook_config.json").write_text(
                    json.dumps(hook_cfg, indent=2, ensure_ascii=False)
                )
                hook_tensors = result.get("hook_tensors")
                if hook_tensors is not None:
                    hook_cpu = {
                        k: v.detach().to("cpu").contiguous().clone()
                        for k, v in hook_tensors.items()
                    }
                    save_file(hook_cpu, str(work / "hook_tensors.safetensors"))
                logger.info("Saved hook config artifact")

            if not skip_delta:
                logger.info(
                    "Saving delta (%d edited keys)",
                    len(edited_names) if edited_names is not None else -1,
                )
                backbone.save_delta(work, edited_names)

        timer.seconds["total"] = round(time.perf_counter() - t_total_0, 4)

        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)

        output_files: dict[str, OutputFileInfo] = {}
        for fpath in sorted(p for p in work.rglob("*") if p.is_file()):
            rel = str(fpath.relative_to(work))
            output_files[rel] = OutputFileInfo(bytes=fpath.stat().st_size, sha256=sha256_file(fpath))

        done = Done(
            method=spec.method,
            spec=spec_dict,
            spec_sha256=spec_sha,
            seeds={"main": spec.seed},
            git_sha=ginfo["sha"],
            git_dirty_diff_sha256=ginfo["dirty_diff_sha256"],
            versions=vers,
            base_component_sha256s=base_hashes,
            output_files=output_files,
            device=device,
            gpu_product=dinfo["gpu_product"],
            gpu_count=dinfo["gpu_count"],
            driver_version=dinfo["driver_version"],
            host=dinfo["host"],
            pod_uid=dinfo["pod_uid"],
            seconds=timer.seconds,
            peak_vram_gb=peak_vram_gb(),
            # Tensors and NumPy values become plain numbers or lists.
            metrics=json.loads(json.dumps(result.get("metrics", {}), default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))),
            status="ok",
            error=None,
        )
        (work / "DONE.json").write_text(json.dumps(done.model_dump(mode="json"), indent=2, ensure_ascii=False))
        commit_out_dir(work, out)
        return done
    except Exception as exc:
        entry = get_method_entry(spec.method)
        if isinstance(exc, FileNotFoundError) and spec.preset is not None and entry is not None:
            exc.add_note(
                f"Preset {spec.preset!r} may name data files that CEUniverse does not ship. Get them from the authors' code "
                f"({entry.original.code_url}), or set your own path or values in hparams."
            )
        timer.seconds["total"] = round(time.perf_counter() - t_total_0, 4)
        logger.exception("Run failed: %s", exc)
        for handler in list(logger.handlers):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)
        failed = Done(
            method=spec.method,
            spec=spec_dict,
            spec_sha256=spec_sha,
            seeds={"main": spec.seed},
            git_sha=ginfo["sha"],
            git_dirty_diff_sha256=ginfo["dirty_diff_sha256"],
            versions=vers,
            base_component_sha256s=base_hashes,
            output_files={},
            device=device,
            gpu_product=dinfo["gpu_product"],
            gpu_count=dinfo["gpu_count"],
            driver_version=dinfo["driver_version"],
            host=dinfo["host"],
            pod_uid=dinfo["pod_uid"],
            seconds=timer.seconds,
            peak_vram_gb=peak_vram_gb(),
            metrics={},
            status="failed",
            error=traceback.format_exc(),
        )
        (work / "FAILED.json").write_text(json.dumps(failed.model_dump(mode="json"), indent=2, ensure_ascii=False))
        raise
