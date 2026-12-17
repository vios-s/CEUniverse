# MIT License — Copyright (c) 2026 CEUniverse authors
"""Parameter selection, freezing, cloning, and edit-summary helpers for denoiser fine-tuning."""
from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from safetensors.torch import load_file

TrainParamSelector = Literal[
    "xattn",
    "noxattn",
    "non_text",
    "selfattn",
    "notime",
    "trce_stage2",
    "text_kv",
    "full",
    "flux_attn",
]

# Matches rohitgandikota/erasing (ESD-u noxattn) and FLUX MMDiT non-text exclusions.
NOXATTN_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "unet.time_embedding.",
    "unet.conv_norm_out.",
    "unet.conv_out.",
    "transformer.time_text_embed.",
    "transformer.norm_out.",
    "transformer.proj_out.",
)


def get_denoiser(backbone: Any) -> tuple[nn.Module, str]:
    """Return ``(denoiser_module, param_prefix)`` for SD UNet or FLUX Transformer."""
    if getattr(backbone, "unet", None) is not None:
        return backbone.unet, "unet."
    if getattr(backbone, "transformer", None) is not None:
        return backbone.transformer, "transformer."
    raise AttributeError(f"Backbone {type(backbone).__name__} has neither .unet nor .transformer")


def select_parameters(backbone: Any, selector: TrainParamSelector) -> dict[str, nn.Parameter]:
    """Return trainable denoiser parameter mapping under canonical selector name."""
    if selector == "xattn":
        return dict(backbone.parameters("text_attn"))
    if selector == "noxattn":
        return {
            k: p
            for k, p in backbone.parameters("non_text").items()
            if not k.startswith(NOXATTN_EXCLUDED_PREFIXES)
        }
    if selector == "non_text":
        return dict(backbone.parameters("non_text"))
    if selector == "notime":
        return {
            k: p
            for k, p in backbone.parameters("all").items()
            if not k.startswith(NOXATTN_EXCLUDED_PREFIXES)
        }
    if selector == "selfattn":
        return {
            k: p
            for k, p in backbone.parameters("all").items()
            if ".attn1." in k or k.startswith("unet.attn1.")
        }
    if selector == "trce_stage2":
        return {
            k: p
            for k, p in backbone.parameters("all").items()
            if ".attn1." in k or ".attn2.to_q." in k
        }
    if selector == "text_kv":
        return dict(backbone.parameters("text_kv"))
    if selector == "flux_attn":  # every attention Linear, ESD-x in the authors' FLUX trainer
        return {
            k: p for k, p in backbone.parameters("all").items() if ".attn." in k and ".norm_" not in k
        }
    if selector == "full":
        return dict(backbone.parameters("all"))
    raise ValueError(f"unknown train parameter selector: {selector!r}")


def configure_trainable_params(
    backbone: Any, selector: TrainParamSelector
) -> tuple[list[str], list[nn.Parameter]]:
    """Freeze text_encoder/vae and non-selected denoiser weights, enabling gradients on selector."""
    for mod in backbone.text_encoders():
        mod.eval()
        mod.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)

    denoiser, _prefix = get_denoiser(backbone)
    denoiser.requires_grad_(False)
    selected = select_parameters(backbone, selector)
    if not selected:
        raise ValueError(f"selector {selector!r} matched 0 parameters")

    dtype = next(iter(selected.values())).dtype
    if dtype in (torch.float16, torch.bfloat16):
        # bfloat16 keeps 8 bits: a step of 1e-5 on a weight of 0.02 is rounded away.
        warnings.warn(
            f"training {dtype} weights directly loses small updates; load the backbone with dtype 'float32'",
            stacklevel=2,
        )
    for param in selected.values():
        param.requires_grad_(True)
    denoiser.train()
    return list(selected.keys()), list(selected.values())


def clone_frozen_unet(backbone: Any) -> nn.Module:
    """Return an eval, gradient-disabled deep copy of the backbone denoiser (UNet or Transformer)."""
    denoiser, _prefix = get_denoiser(backbone)
    teacher = copy.deepcopy(denoiser)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


clone_frozen_denoiser = clone_frozen_unet


def snapshot_parameters_cpu(
    backbone: Any, keys: list[str] | None = None
) -> dict[str, torch.Tensor]:
    """Copy denoiser parameters to detached CPU tensors for post-training verification."""
    all_params = backbone.parameters("all")
    target_keys = list(all_params.keys()) if keys is None else list(keys)
    return {k: all_params[k].detach().cpu().clone() for k in target_keys}


def summarize_parameter_edits(
    before_cpu: dict[str, torch.Tensor], backbone: Any, selected_keys: list[str]
) -> dict[str, Any]:
    """Verify finiteness and frozen invariance across all UNet parameters and compute edit norms."""
    all_params = backbone.parameters("all")
    selected_set = set(selected_keys)

    max_frozen_abs = 0.0
    rel_norms: list[float] = []
    n_changed = 0

    with torch.no_grad():
        for name, param in all_params.items():
            cur = param.detach().cpu()
            if not torch.isfinite(cur).all():
                raise RuntimeError(f"non-finite parameter detected after training: {name}")
            if name not in before_cpu:
                continue
            prev = before_cpu[name]
            diff = cur.to(torch.float64) - prev.to(torch.float64)
            abs_diff = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
            if name in selected_set:
                if abs_diff > 0.0:
                    n_changed += 1
                base_norm = max(float(prev.to(torch.float64).norm().item()), 1e-12)
                rel_norms.append(float(diff.norm().item()) / base_norm)
            else:
                if abs_diff > max_frozen_abs:
                    max_frozen_abs = abs_diff

    if max_frozen_abs > 0.0:
        raise RuntimeError(f"frozen parameters modified during training: max_abs={max_frozen_abs:.3e}")

    mean_rel = float(sum(rel_norms) / len(rel_norms)) if rel_norms else 0.0
    max_rel = max(rel_norms) if rel_norms else 0.0
    return {
        "n_tensors": len(selected_keys),
        "n_changed": n_changed,
        "max_frozen_abs_diff": max_frozen_abs,
        "edit_rel_norm_mean": round(mean_rel, 6),
        "edit_rel_norm_max": round(max_rel, 6),
    }


def load_released_weights(
    backbone: Any, module: torch.nn.Module, released: torch.nn.Module | str | Path, prefix: str
) -> dict[str, Any]:
    """Copy an authors' released component into ``module`` and return a runner result for it.

    ``released`` is a loaded component, a ``.safetensors`` file or a ``.pt`` state dict, which is read without running
    pickled code.

    Raises if the two components do not have exactly the same parameters.
    """
    before = {k: p.detach().cpu().clone() for k, p in module.named_parameters()}
    if isinstance(released, torch.nn.Module):
        state = released.state_dict()
    elif str(released).endswith(".safetensors"):
        state = load_file(str(released))
    else:
        state = torch.load(released, map_location="cpu", weights_only=True)
    # Some authors save a wrapper module, and transformers 5 dropped the "text_model." level.
    own = module.state_dict()
    if any(k.startswith(f"{prefix}.") for k in state):
        state = {k.removeprefix(f"{prefix}."): v for k, v in state.items() if k.startswith(f"{prefix}.")}
    state = {k if k in own else k.removeprefix("text_model."): v for k, v in state.items() if not k.endswith("position_ids")}
    module.load_state_dict(state, strict=True)
    edited = [f"{prefix}.{k}" for k, p in module.named_parameters() if not torch.equal(before[k], p.detach().cpu())]
    if not edited:
        raise ValueError(f"The released {prefix} is identical to the base model: wrong checkpoint or wrong base.")
    unknown = set(edited) - set(backbone.parameters("all")) - set(backbone.parameters("text_encoder"))
    if unknown:
        raise RuntimeError(f"Unexpected parameter names: {sorted(unknown)[:3]}")
    sq = sum(float((before[k] - p.detach().cpu().to(before[k].dtype)).norm()) ** 2 for k, p in module.named_parameters())
    base_sq = sum(float(v.norm()) ** 2 for v in before.values())
    return {
        "edited": edited,
        "metrics": {"released_weights": True, "n_edited_params": len(edited), "rel_weight_change": (sq / base_sq) ** 0.5},
    }
