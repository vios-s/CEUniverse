"""Unified artifact reloader for all CEUniverse saved method outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from ceu.backbones.base import Backbone, check_base_hashes
from ceu.registry import get_method_module


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _attach_adavd(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.adavd import install_adavd_processors

    target_records: dict[str, dict[str, torch.Tensor]] = {}
    for layer_name in cfg.get("layers", []):
        prefix = f"{layer_name.replace('.', '_')}__"
        entry = {
            k[len(prefix) :]: v
            for k, v in tensors.items()
            if k.startswith(prefix)
        }
        if entry:
            target_records[layer_name] = entry

    sig_cfg = cfg.get("sigmoid_setting")
    sigmoid_tuple = (
        (float(sig_cfg[0]), float(sig_cfg[1]), float(sig_cfg[2]))
        if sig_cfg is not None
        else None
    )
    install_adavd_processors(
        backbone.unet,
        atten_type=cfg["atten_type"],
        record=False,
        record_type=cfg["record_type"],
        n_concepts=int(cfg["n_concepts"]),
        sigmoid_setting=sigmoid_tuple,
        decomp_timestep=int(cfg["decomp_timestep"]),
        target_records=target_records,
    )


def _attach_safree(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.safree import install_safree_hooks

    install_safree_hooks(backbone, cfg, tensors)


def _attach_tokenerase(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.tokenerase import install_tokenerase_hook, remove_tokenerase_hooks

    remove_tokenerase_hooks(backbone)
    learned_vec = tensors["eraser_token_embed"].to(device=backbone.device)
    install_tokenerase_hook(backbone, learned_vec, float(cfg["default_inference_scale"]))


def _attach_sld(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.sld import _make_sld_unet_hook, remove_sld_hooks

    remove_sld_hooks(backbone)
    safety_cond = tensors["safety_cond"].to(device=backbone.device)
    handle = backbone.unet.register_forward_hook(
        _make_sld_unet_hook(
            safety_cond,
            sld_guidance_scale=float(cfg["sld_guidance_scale"]),
            sld_warmup_steps=int(cfg["sld_warmup_steps"]),
            sld_threshold=float(cfg["sld_threshold"]),
            sld_momentum_scale=float(cfg["sld_momentum_scale"]),
            sld_mom_beta=float(cfg["sld_mom_beta"]),
        ),
        with_kwargs=True,
    )
    setattr(backbone, "_sld_hook_handle", handle)
    setattr(backbone.unet, "_ceu_sld_hook_handle", handle)


def _attach_trasce(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.trasce import install_trasce_hooks

    install_trasce_hooks(backbone, cfg, tensors["neg_cond"])


def _attach_semantic_surgery(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.semantic_surgery import install_semantic_surgery_hook

    install_semantic_surgery_hook(backbone, cfg, tensors["d_concepts"].to(device=backbone.device))


_HOOK_ATTACHERS = {
    "adavd": _attach_adavd,
    "safree": _attach_safree,
    "tokenerase": _attach_tokenerase,
    "sld": _attach_sld,
    "trasce": _attach_trasce,
    "semantic_surgery": _attach_semantic_surgery,
}


def _attach_cpe(backbone: Backbone, cfg: dict[str, Any], state: dict[str, torch.Tensor]) -> None:
    from ceu.methods.cpe import CPENetworkResAG

    existing = getattr(backbone, "_cpe_network", None)
    if existing is not None and hasattr(existing, "detach"):
        existing.detach()

    network = CPENetworkResAG(
        backbone.unet,
        rank=int(cfg["rank"]),
        alpha=float(cfg["alpha"]),
        gate_rank=int(cfg["gate_rank"]),
        n_head=int(cfg["n_head"]),
        n_concepts=int(cfg["n_concepts"]),
    )
    network.load_state_dict(state, strict=True)
    network.to(device=backbone.device, dtype=backbone.dtype)
    network.eval()
    network.attach()
    setattr(backbone, "_cpe_network", network)


def _attach_receler(backbone: Backbone, cfg: dict[str, Any], state: dict[str, torch.Tensor]) -> None:
    from ceu.methods.receler import RecelerEraserBank

    existing = getattr(backbone, "_receler_bank", None)
    if existing is not None and hasattr(existing, "detach"):
        existing.detach()

    bank = RecelerEraserBank(backbone.unet, rank=int(cfg["rank"]))
    bank.load_state_dict(state, strict=True)
    bank.to(device=backbone.device, dtype=backbone.dtype)
    bank.eval()
    bank.attach()
    setattr(backbone, "_receler_bank", bank)


_GATED_LORA_ATTACHERS = {
    "cpe": _attach_cpe,
    "receler": _attach_receler,
}


def _resolve_attacher(builtin: dict[str, Any], method: Any, cfg_path: Path) -> Any:
    """Built-in attacher, else the method module's own ``attach(backbone, cfg, tensors)``."""
    if method in builtin:
        return builtin[method]
    try:
        attacher = getattr(get_method_module(str(method)), "attach", None)
    except ModuleNotFoundError as exc:
        raise ValueError(f"cannot reload {cfg_path}: method {method!r} is unavailable ({exc})") from exc
    if attacher is None:
        raise ValueError(f"cannot reload {cfg_path}: method {method!r} defines no attach(backbone, cfg, tensors)")
    return attacher


def attach_saved_artifact(
    backbone: Backbone,
    artifact_dir: str | Path,
    *,
    strict_base: bool = True,
) -> dict[str, Any]:
    """Load any CEUniverse saved run artifact (delta, hook_config, or gated_lora) onto ``backbone``."""
    art_dir = Path(artifact_dir)
    if not art_dir.is_dir():
        raise FileNotFoundError(f"Artifact directory does not exist: {art_dir}")

    delta_json = art_dir / "delta.json"
    hook_cfg_path = art_dir / "hook_config.json"
    has_delta = delta_json.is_file()
    done_path = art_dir / "DONE.json"
    done = _load_json(done_path) if done_path.is_file() else {}
    if strict_base:  # deltas carry the same hashes; hook configs and adapters do not
        check_base_hashes(done.get("base_component_sha256s") or {}, getattr(backbone, "_base_hashes", {}))
    if has_delta:
        backbone.load_delta(art_dir, strict_base=strict_base)
    if has_delta and not hook_cfg_path.is_file():
        return {"kind": "delta", "method": done.get("method")}

    if hook_cfg_path.is_file():
        cfg = _load_json(hook_cfg_path)
        method = cfg.get("method")
        attacher = _resolve_attacher(_HOOK_ATTACHERS, method, hook_cfg_path)
        tensors_path = art_dir / "hook_tensors.safetensors"
        tensors = load_file(str(tensors_path), device="cpu") if tensors_path.is_file() else {}
        attacher(backbone, cfg, tensors)
        return {"kind": "delta+hook_config" if has_delta else "hook_config", "method": method}

    lora_cfg_path = art_dir / "lora_adapter" / "adapter_config.json"
    if lora_cfg_path.is_file():
        cfg = _load_json(lora_cfg_path)
        method = cfg.get("method")
        attacher = _resolve_attacher(_GATED_LORA_ATTACHERS, method, lora_cfg_path)
        state = load_file(str(art_dir / "lora_adapter" / "adapter_model.safetensors"), device="cpu")
        attacher(backbone, cfg, state)
        return {"kind": "gated_lora", "method": method}

    raise FileNotFoundError(
        f"No recognized CEUniverse artifact (delta.json, hook_config.json, lora_adapter/adapter_config.json) in {art_dir}"
    )
