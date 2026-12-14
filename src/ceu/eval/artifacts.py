"""Unified artifact reloader for all CEUniverse saved method outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file

from ceu.backbones.base import Backbone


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
    from ceu.methods.safree import SAFREEAttnProcessor

    p_c = tensors["P_C"].to(device=backbone.device)
    target_layers = set(cfg.get("layers", []))
    installed = 0
    for name, mod in backbone.unet.named_modules():
        if (name in target_layers or (not target_layers and name.endswith("attn2"))) and hasattr(mod, "set_processor"):
            mod.set_processor(
                SAFREEAttnProcessor(
                    p_c,
                    alpha=float(cfg["alpha"]),
                    svf_beta=float(cfg["svf_beta"]),
                    total_steps=int(cfg["total_steps"]),
                    enable_fft_reattn=bool(cfg["enable_fft_reattn"]),
                    alpha_fft=float(cfg["alpha_fft"]),
                )
            )
            installed += 1
    if installed == 0:
        raise RuntimeError(f"SAFREE reload matched 0 UNet attn2 modules (expected {len(target_layers)}).")


def _attach_mce(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.mce import MCEHookBank

    existing = getattr(backbone, "_mce_hook_bank", None)
    if existing is not None and hasattr(existing, "detach"):
        existing.detach()

    layers: list[str] = list(cfg["layers"])
    layer_map = {name: mod for name, mod in backbone.unet.named_modules()}
    missing = [n for n in layers if n not in layer_map]
    if missing:
        raise RuntimeError(f"MCE reload missing UNet layers: {missing[:5]}")

    bank = MCEHookBank(
        backbone.unet,
        target_suffixes=layers,
        masking=cfg.get("masking", "hard_discrete"),
    )
    # Exact layer-name filter in case one saved layer name is a suffix of another module name.
    layer_set = set(layers)
    kept_indices = [i for i, n in enumerate(bank.layer_names) if n in layer_set]
    if [bank.layer_names[i] for i in kept_indices] != layers:
        idx_by_name = {n: i for i, n in enumerate(bank.layer_names)}
        kept_indices = [idx_by_name[n] for n in layers]
    bank.lambs = nn.ParameterList([bank.lambs[i] for i in kept_indices])
    bank.layer_names = [bank.layer_names[i] for i in kept_indices]
    bank._targets = [bank._targets[i] for i in kept_indices]

    bank.eval_mode = True
    bank.binary_masks = [
        tensors[name.replace(".", "_")].detach().to(device=backbone.device, dtype=backbone.dtype).clone()
        for name in bank.layer_names
    ]
    bank.attach()
    setattr(backbone, "_mce_hook_bank", bank)


def _attach_concept_steerers(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.concept_steerers import _make_steering_hook, _resolve_hook_target

    existing = getattr(backbone.text_encoder, "_ceu_concept_steerer_hooks", None)
    if existing:
        for h in existing:
            h.remove()
        existing.clear()

    delta_c = tensors["steering_delta"].to(device=backbone.device)
    _layer_name, hook_module = _resolve_hook_target(backbone, int(cfg["target_layer_idx"]))
    handle = hook_module.register_forward_hook(
        _make_steering_hook(
            delta_c,
            steer_lambda=float(cfg["steer_lambda"]),
            skip_bos=bool(cfg.get("skip_bos", True)),
        )
    )
    hooks = getattr(backbone.text_encoder, "_ceu_concept_steerer_hooks", None)
    if hooks is None:
        hooks = []
        setattr(backbone.text_encoder, "_ceu_concept_steerer_hooks", hooks)
    hooks.append(handle)


def _attach_tokenerase(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.tokenerase import _make_tokenerase_runtime_hook

    existing = getattr(backbone.text_encoder, "_ceu_tokenerase_hooks", None)
    if existing:
        for h in existing:
            h.remove()
        existing.clear()

    learned_vec = tensors["eraser_token_embed"].to(device=backbone.device)
    handle = backbone.text_encoder.register_forward_hook(
        _make_tokenerase_runtime_hook(learned_vec, float(cfg["default_inference_scale"]))
    )
    hooks = getattr(backbone.text_encoder, "_ceu_tokenerase_hooks", None)
    if hooks is None:
        hooks = []
        setattr(backbone.text_encoder, "_ceu_tokenerase_hooks", hooks)
    hooks.append(handle)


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
    from ceu.methods.trasce import _make_trasce_unet_hook, remove_trasce_hooks

    remove_trasce_hooks(backbone)
    neg_cond = tensors["neg_cond"].to(device=backbone.device)
    hook_kwargs: dict[str, Any] = {
        "guidance_loss_scale": float(cfg["guidance_loss_scale"]),
        "discrepancy_scale": float(cfg["discrepancy_scale"]),
        "sigma": float(cfg["sigma"]),
        "warmup_steps": int(cfg["warmup_steps"]),
        "end_step": int(cfg["end_step"]),
    }
    if "use_negative_cfg" in cfg:
        hook_kwargs["use_negative_cfg"] = bool(cfg["use_negative_cfg"])
    handle = backbone.unet.register_forward_hook(
        _make_trasce_unet_hook(neg_cond, **hook_kwargs),
        with_kwargs=True,
    )
    setattr(backbone, "_trasce_hook_handle", handle)
    setattr(backbone.unet, "_ceu_trasce_hook_handle", handle)


def _attach_semantic_surgery(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    from ceu.methods.semantic_surgery import _make_semantic_surgery_hook, remove_semantic_surgery_hooks

    remove_semantic_surgery_hooks(backbone)
    d_concepts = tensors["d_concepts"].to(device=backbone.device)
    u_concepts = tensors["u_concepts"].to(device=backbone.device)
    eos_token_id = getattr(backbone.tokenizer, "eos_token_id", None) if backbone.tokenizer is not None else None
    handle = backbone.text_encoder.register_forward_hook(
        _make_semantic_surgery_hook(
            d_concepts,
            u_concepts,
            eos_token_id=int(eos_token_id) if eos_token_id is not None else None,
            beta=float(cfg["beta"]),
            gamma=float(cfg["gamma"]),
            alpha_threshold=float(cfg["alpha_threshold"]),
            lambda_weight=float(cfg["lambda_weight"]),
        ),
        with_kwargs=True,
    )
    setattr(backbone, "_semantic_surgery_hook_handle", handle)
    setattr(backbone.text_encoder, "_ceu_semantic_surgery_hook_handle", handle)


_HOOK_ATTACHERS = {
    "adavd": _attach_adavd,
    "safree": _attach_safree,
    "mce": _attach_mce,
    "concept_steerers": _attach_concept_steerers,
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


def _attach_gloce(backbone: Backbone, cfg: dict[str, Any], state: dict[str, torch.Tensor]) -> None:
    from ceu.methods.gloce import GLoCELayerOutProp, find_gloce_target_modules

    existing = getattr(backbone, "_gloce_layers", None)
    if existing is not None:
        for layer in existing:
            if hasattr(layer, "detach"):
                layer.detach()

    layers = nn.ModuleList()
    matched = find_gloce_target_modules(backbone.unet, cfg["scope"])
    for name, mod in matched:
        kwargs: dict[str, Any] = {
            "gate_rank": int(cfg["gate_rank"]),
            "update_rank": int(cfg["update_rank"]),
            "degen_rank": int(cfg["degen_rank"]),
            "n_concepts": 1,
            "eta": float(cfg.get("eta", 1.0)),
            "apply_after_step": int(cfg.get("apply_after_step", 0)),
            "use_gate": bool(cfg.get("use_gate", True)),
        }
        if "skip_bos" in cfg:
            kwargs["skip_bos"] = bool(cfg["skip_bos"])
        layer = GLoCELayerOutProp(
            f"lora_gloce_{name}".replace(".", "_"),
            mod,
            **kwargs,
        )
        layers.append(layer)

    layers.load_state_dict(state, strict=True)
    layers.to(device=backbone.device, dtype=backbone.dtype)
    layers.eval()
    for layer in layers:
        layer.enabled = True
        layer.attach()
    setattr(backbone, "_gloce_layers", layers)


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
    "gloce": _attach_gloce,
    "receler": _attach_receler,
}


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
    if delta_json.is_file():
        backbone.load_delta(art_dir, strict_base=strict_base)
        done_path = art_dir / "DONE.json"
        method = _load_json(done_path).get("method") if done_path.is_file() else None
        return {"kind": "delta", "method": method}

    hook_cfg_path = art_dir / "hook_config.json"
    if hook_cfg_path.is_file():
        cfg = _load_json(hook_cfg_path)
        method = cfg.get("method")
        attacher = _HOOK_ATTACHERS.get(str(method))
        if attacher is None:
            raise ValueError(f"Unsupported hook_config method {method!r} in {hook_cfg_path}")
        tensors_path = art_dir / "hook_tensors.safetensors"
        tensors = load_file(str(tensors_path), device="cpu") if tensors_path.is_file() else {}
        attacher(backbone, cfg, tensors)
        return {"kind": "hook_config", "method": method}

    lora_cfg_path = art_dir / "lora_adapter" / "adapter_config.json"
    if lora_cfg_path.is_file():
        cfg = _load_json(lora_cfg_path)
        method = cfg.get("method")
        attacher = _GATED_LORA_ATTACHERS.get(str(method))
        if attacher is None:
            raise ValueError(
                f"Unsupported unmerged lora_adapter method {method!r} in {lora_cfg_path}"
            )
        state = load_file(str(art_dir / "lora_adapter" / "adapter_model.safetensors"), device="cpu")
        attacher(backbone, cfg, state)
        return {"kind": "gated_lora", "method": method}

    raise FileNotFoundError(
        f"No recognized CEUniverse artifact (delta.json, hook_config.json, lora_adapter/adapter_config.json) in {art_dir}"
    )
