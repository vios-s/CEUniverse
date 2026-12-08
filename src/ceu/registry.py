# MIT License — Copyright (c) 2026 CEUniverse authors
"""Method registry loader and method-module discovery."""
from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import yaml

from ceu.manifest import sha256_json
from ceu.spec import MethodEntry


def load_registry(directory: str | Path) -> dict[str, MethodEntry]:
    """Load and validate all methods/*.yaml manifests (ignoring _-prefixed files)."""
    reg_dir = Path(directory)
    if not reg_dir.is_dir():
        raise FileNotFoundError(f"registry directory does not exist: {reg_dir}")

    entries: dict[str, MethodEntry] = {}
    for path in sorted(reg_dir.glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        raw = yaml.safe_load(path.read_text())
        entry = MethodEntry.model_validate(raw)
        if entry.id != path.stem:
            raise ValueError(f"method id {entry.id!r} does not match file stem {path.stem!r}")
        if entry.id in entries:
            raise ValueError(f"duplicate method id {entry.id!r}")
        entries[entry.id] = entry
    return entries


def registry_sha256(directory: str | Path) -> str:
    """Stable SHA-256 over the full validated registry contents."""
    entries = load_registry(directory)
    payload = {k: entries[k].model_dump(mode="json") for k in sorted(entries)}
    return sha256_json(payload)


def get_method_module(method_id: str) -> ModuleType:
    """Import ceu.methods.<id>, falling back to ceu.methods_nc.<id>."""
    for pkg in ("ceu.methods", "ceu.methods_nc"):
        mod_name = f"{pkg}.{method_id}"
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name:
                continue
            raise
    raise ModuleNotFoundError(f"no method module found for {method_id!r} in ceu.methods or ceu.methods_nc")
