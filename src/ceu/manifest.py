# MIT License — Copyright (c) 2026 CEUniverse authors
"""Hashing, environment capture, timing, and git provenance helpers."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """Compute canonical SHA-256 hex digest of a JSON-serialisable object."""
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prepare_out_dir(out: Path) -> Path:
    """Return a fresh sibling ``<out>.partial`` work dir, refusing to replace a non-empty ``out``.

    An old ``.partial`` is deleted, so that a restarted job can take over: never give two live jobs one ``out``.
    """
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"refusing to overwrite existing non-empty output path {out}")
    work = out.parent / f"{out.name}.partial"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    return work


def artifact_sha256(run_dir: str | Path | None) -> str | None:
    """Hash of the saved weights of a run (delta, hook tensors or adapter), else of its hook config."""
    for name in ("edited.safetensors", "hook_tensors.safetensors", "lora_adapter/adapter_model.safetensors", "hook_config.json"):
        if run_dir is not None and (path := Path(run_dir) / name).is_file():
            return sha256_file(path)
    return None


def commit_out_dir(work: Path, out: Path) -> None:
    """Move ``work`` to ``out``; rmdir raises (deleting nothing) if ``out`` gained files meanwhile."""
    if out.exists():
        out.rmdir()
    work.rename(out)


def _call(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """``subprocess.run``, with a missing program reported as a failed call."""
    try:
        return subprocess.run(cmd, **kwargs)
    except FileNotFoundError:
        return subprocess.CompletedProcess(cmd, 127, "", "")


def git_info(root: str | Path) -> dict[str, Any]:
    """Return {sha, dirty, dirty_diff_sha256}; nulls unless ``root`` is itself a git top level.

    The top-level check stops an installed package reporting the commit of whichever
    project happens to contain its virtualenv.
    """
    root_path = Path(root).resolve()
    res = _call(
        ["git", "-C", str(root_path), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or Path(res.stdout.strip()).resolve() != root_path:
        return {"sha": None, "dirty": False, "dirty_diff_sha256": None}

    head = _call(
        ["git", "-C", str(root_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    sha = head.stdout.strip() if head.returncode == 0 else None

    status = _call(
        ["git", "-C", str(root_path), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else False

    diff_sha: str | None = None
    if dirty:
        diff = _call(
            ["git", "-C", str(root_path), "diff", "HEAD"],
            capture_output=True,
            check=False,
        )
        if diff.returncode == 0:
            diff_sha = hashlib.sha256(diff.stdout).hexdigest()
        else:
            diff_sha = hashlib.sha256(status.stdout.encode("utf-8")).hexdigest()

    return {"sha": sha, "dirty": dirty, "dirty_diff_sha256": diff_sha}


def versions() -> dict[str, Any]:
    """Capture Python and core ML library versions."""
    import torch

    out: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
    }
    for pkg in ("diffusers", "transformers", "peft", "accelerate", "huggingface_hub", "safetensors"):
        try:
            out[pkg] = importlib.import_module(pkg).__version__
        except Exception:
            out[pkg] = None
    return out


def device_info(device: str) -> dict[str, Any]:
    """Capture host, pod, and (when device is cuda) GPU/driver metadata."""
    gpu_product: str | None = None
    gpu_count = 0
    driver_version: str | None = None
    if str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            gpu_count = int(torch.cuda.device_count())
            gpu_product = torch.cuda.get_device_name(0)
            smi = _call(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            if smi.returncode == 0 and smi.stdout.strip():
                driver_version = smi.stdout.strip().splitlines()[0].strip()
    return {
        "gpu_product": gpu_product,
        "gpu_count": gpu_count,
        "driver_version": driver_version,
        "host": platform.node(),
        "pod_uid": os.environ.get("POD_UID") or os.environ.get("NODE_NAME"),
    }


def peak_vram_gb() -> float:
    """Return peak allocated CUDA VRAM in GB (0.0 on CPU)."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return round(float(torch.cuda.max_memory_allocated()) / (1024**3), 4)


def component_hashes(
    path: str | Path,
    components: tuple[str, ...] = ("unet", "transformer", "text_encoder", "text_encoder_2"),
) -> dict[str, str]:
    """Hash *.safetensors files under each component subfolder of a model directory."""
    root = Path(path)
    out: dict[str, str] = {}
    for comp in components:
        comp_dir = root / comp
        if not comp_dir.is_dir():
            continue
        files = sorted(comp_dir.glob("*.safetensors"))
        if len(files) == 1:
            out[comp] = sha256_file(files[0])
        elif len(files) > 1:
            for f in files:
                out[f"{comp}/{f.name}"] = sha256_file(f)
    return out


class Timer:
    """Context manager recording phase durations into a dict."""

    def __init__(self, target: dict[str, float] | None = None) -> None:
        self.seconds: dict[str, float] = target if target is not None else {}

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = round(time.perf_counter() - t0, 4)
