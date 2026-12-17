# MIT License — Copyright (c) 2026 CEUniverse authors
"""Method registry loader and method-module discovery."""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.resources
import importlib.util
import logging
import os
from pathlib import Path
from types import ModuleType

import yaml

from ceu.manifest import sha256_json
from ceu.spec import MethodEntry

_LOG = logging.getLogger("ceu")

PLUGIN_GROUP = "ceu.methods"
_MANIFEST_FAMILIES = {"sd14": "sd_unet", "sdxl": "sdxl_unet", "flux1_dev": "flux_mmdit"}


def default_registry_dir() -> Path:
    """Resolve method manifests from the editable repo checkout, else packaged data."""
    repo_methods = Path(__file__).resolve().parents[2] / "methods"
    if repo_methods.is_dir() and any(repo_methods.glob("*.yaml")):
        return repo_methods
    return Path(str(importlib.resources.files("ceu") / "data" / "methods"))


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


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:  # parent package absent, e.g. methods_nc/ deleted
        return False


def plugin_methods() -> dict[str, importlib.metadata.EntryPoint]:
    """Third-party methods advertised under the ``ceu.methods`` entry-point group."""
    return {ep.name: ep for ep in importlib.metadata.entry_points(group=PLUGIN_GROUP)}


def get_method_module(method_id: str) -> ModuleType:
    """Resolve a method: built-in, then non-commercial built-in, then installed plugin."""
    core = f"ceu.methods.{method_id}"
    if _module_exists(core):
        return importlib.import_module(core)

    nc = f"ceu.methods_nc.{method_id}"
    if _module_exists(nc):
        if os.environ.get("CEU_DISABLE_NC") == "1":
            raise PermissionError(
                f"Non-commercial method {method_id!r} (ceu.methods_nc) is blocked because CEU_DISABLE_NC=1."
            )
        _LOG.warning(
            "Loading non-commercial method %r from ceu.methods_nc (NTU Non-Commercial Research Only; see ceu/methods_nc/LICENSE-NONCOMMERCIAL.md).",
            method_id,
        )
        return importlib.import_module(nc)

    plugin = plugin_methods().get(method_id)
    if plugin is not None:
        module = plugin.load()
        missing = [a for a in ("CAPS", "HParams", "run") if not hasattr(module, a)]
        if missing:
            raise TypeError(f"plugin method {method_id!r} ({plugin.value}) does not define {missing}")
        return module
    raise ModuleNotFoundError(
        f"no method module found for {method_id!r} in ceu.methods, ceu.methods_nc, "
        f"or installed {PLUGIN_GROUP!r} entry points"
    )


def get_method_entry(method_id: str) -> MethodEntry | None:
    """Load one built-in manifest, or None when the method has none (plugins)."""
    path = default_registry_dir() / f"{method_id}.yaml"
    if not path.is_file():
        return None
    return MethodEntry.model_validate(yaml.safe_load(path.read_text()))


def supported_families(method_id: str, module: ModuleType) -> set[str] | None:
    """Backbone families a method supports: module ``FAMILIES``, else its manifest, else None (unknown)."""
    declared = getattr(module, "FAMILIES", None)
    if declared is not None:
        return set(declared)
    entry = get_method_entry(method_id)
    if entry is None:
        return None
    return {
        _MANIFEST_FAMILIES[name]
        for name, status in entry.backbones.items()
        if status in ("primary", "supported") and name in _MANIFEST_FAMILIES
    }
