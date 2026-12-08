# MIT License — Copyright (c) 2026 CEUniverse authors
"""Deterministic fake erasure method used only by runner tests."""
from __future__ import annotations

import logging
from typing import Any

import torch
from pydantic import BaseModel

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}


class HParams(BaseModel):
    scale: float = 0.5


def run(backbone: Any, spec: Any, hparams: HParams, log: logging.Logger) -> dict[str, Any]:
    targets = backbone.edit_targets("text_kv")
    edited: list[str] = []
    with torch.no_grad():
        for name, mod in targets.items():
            mod.weight.mul_(1.0 + hparams.scale)
            edited.append(f"unet.{name}.weight")
    log.info("fake_method scaled %d tensors by %.4f", len(edited), 1.0 + hparams.scale)
    return {"edited": edited, "metrics": {"n_edited": len(edited), "scale": hparams.scale}}
