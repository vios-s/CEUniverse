# MIT License — Copyright (c) 2026 CEUniverse authors
"""PEFT LoRA and lightweight low-rank linear adapter helpers for Wave-2/4 methods."""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_json_safe(x) for x in obj)
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    return obj


def attach_peft_lora(
    model: nn.Module,
    target_modules: list[str],
    *,
    rank: int = 4,
    lora_alpha: int = 4,
    lora_dropout: float = 0.0,
    init_lora_weights: bool | str = True,
) -> nn.Module:
    """Wrap model with a frozen-base PEFT LoRA adapter targeting specified submodules."""
    cfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        init_lora_weights=init_lora_weights,
        target_modules=list(target_modules),
        bias="none",
    )
    peft_model = get_peft_model(model, cfg)
    return peft_model


def extract_peft_lora_artifacts(
    peft_model: nn.Module, adapter_name: str = "default"
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Extract CPU-cloned LoRA state dict and JSON-serializable adapter_config dict."""
    raw_sd = get_peft_model_state_dict(peft_model, adapter_name=adapter_name)
    lora_sd = {k: v.detach().to("cpu").contiguous().clone() for k, v in raw_sd.items()}
    cfg = peft_model.peft_config[adapter_name].to_dict()
    return lora_sd, _to_json_safe(cfg)


def merge_and_unload_peft_lora(
    peft_model: nn.Module,
    base_snapshot_cpu: dict[str, torch.Tensor],
    *,
    prefix: str = "unet.",
) -> tuple[nn.Module, list[str]]:
    """Merge PEFT LoRA weights into the base module and return changed parameter keys."""
    merged = peft_model.merge_and_unload()
    edited_keys: list[str] = []
    with torch.no_grad():
        for name, param in merged.named_parameters():
            full_key = f"{prefix}{name}"
            if full_key not in base_snapshot_cpu:
                edited_keys.append(full_key)
                continue
            if not torch.equal(param.detach().to("cpu"), base_snapshot_cpu[full_key]):
                edited_keys.append(full_key)
    return merged, sorted(edited_keys)


class LowRankLinearWrapper(nn.Module):
    """Drop-in frozen base nn.Linear with a trainable rank-r LoRA delta (scale * up(down(x)))."""

    def __init__(self, base: nn.Linear, rank: int = 1, alpha: float | None = None) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = alpha
        self.scale = (float(alpha) / float(rank)) if alpha is not None else 1.0

        device = base.weight.device
        dtype = base.weight.dtype
        self.down = nn.Linear(base.in_features, self.rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(self.rank, base.out_features, bias=False, device=device, dtype=dtype)
        nn.init.normal_(self.down.weight, std=1.0 / float(self.rank))
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + self.scale * (self.up.weight @ self.down.weight)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def delta_weight(self) -> torch.Tensor:
        return self.scale * (self.up.weight @ self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.up(self.down(x))


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def install_kv_lora_wrappers(
    unet: nn.Module,
    *,
    rank: int = 1,
    alpha: float | None = None,
    include_to_k: bool = True,
    include_to_v: bool = True,
) -> dict[str, LowRankLinearWrapper]:
    """Replace attn2 to_k/to_v Linears on unet with LowRankLinearWrapper modules."""
    wrappers: dict[str, LowRankLinearWrapper] = {}
    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in unet.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if include_to_k and name.endswith("attn2.to_k"):
            targets.append((name, mod))
        elif include_to_v and name.endswith("attn2.to_v"):
            targets.append((name, mod))

    for name, lin in targets:
        wrapper = LowRankLinearWrapper(lin, rank=rank, alpha=alpha)
        _set_submodule(unet, name, wrapper)
        wrappers[name] = wrapper
    return wrappers


def remove_kv_lora_wrappers(
    unet: nn.Module,
    wrappers: dict[str, LowRankLinearWrapper],
    *,
    merge: bool = False,
) -> None:
    """Restore original nn.Linear modules replaced by install_kv_lora_wrappers."""
    for name, wrapper in wrappers.items():
        if merge:
            with torch.no_grad():
                wrapper.base.weight.add_(wrapper.delta_weight().to(dtype=wrapper.base.weight.dtype))
        _set_submodule(unet, name, wrapper.base)
