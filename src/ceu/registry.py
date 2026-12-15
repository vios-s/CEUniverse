# MIT License — Copyright (c) 2026 CEUniverse authors
"""Method registry loader and method-module discovery."""
from __future__ import annotations

import importlib
import importlib.resources
import logging
import os
from pathlib import Path
from types import ModuleType

import yaml

from ceu.manifest import sha256_json
from ceu.spec import MethodEntry

_LOG = logging.getLogger("ceu")


def default_registry_dir() -> Path:
    """Resolve method manifests directory in cwd, editable repo checkout, or packaged data."""
    cwd_methods = Path("methods")
    if cwd_methods.is_dir() and any(cwd_methods.glob("*.yaml")):
        return cwd_methods
    repo_methods = Path(__file__).resolve().parents[2] / "methods"
    if repo_methods.is_dir() and any(repo_methods.glob("*.yaml")):
        return repo_methods
    pkg_methods = Path(str(importlib.resources.files("ceu") / "data" / "methods"))
    if pkg_methods.is_dir():
        return pkg_methods
    return cwd_methods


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
            if pkg == "ceu.methods_nc":
                mod = importlib.import_module(mod_name)
                if os.environ.get("CEU_DISABLE_NC") == "1":
                    raise PermissionError(
                        f"Non-commercial method {method_id!r} (ceu.methods_nc) is blocked because CEU_DISABLE_NC=1."
                    )
                _LOG.warning(
                    "Loading non-commercial method %r from ceu.methods_nc (NTU Non-Commercial Research Only; see ceu/methods_nc/LICENSE-NONCOMMERCIAL.md).",
                    method_id,
                )
                return mod
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name:
                continue
            raise
    raise ModuleNotFoundError(f"no method module found for {method_id!r} in ceu.methods or ceu.methods_nc")
