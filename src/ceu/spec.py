# MIT License — Copyright (c) 2026 CEUniverse authors
"""Typed pydantic v2 schemas for RunSpec, MethodEntry, and Done manifests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BackboneRef(_StrictModel):
    """The base model a run edits."""

    id: str = Field(description="Short label for the model, e.g. sd14, sdxl or flux1_dev.")
    path: Path = Field(description="Local diffusers folder (with model_index.json).")
    component_sha256: dict[str, str] = Field(
        default_factory=dict, description="Expected hashes of the model files; filled in and checked by the runner."
    )
    dtype: Literal["float32", "float16", "bfloat16"] = Field("float32", description="Precision for training.")


class RunSpec(_StrictModel):
    """One erasure run: which method, on which model, for which concepts. Saved as JSON and run with ``ceu run``."""

    schema_version: str = Field("1.0", description="Version of this format.")
    method: str = Field(description="Method id, as listed by `ceu registry list`.")
    backbone: BackboneRef = Field(description="The base model.")
    erase: list[str] = Field(description="Concepts or prompts to erase, e.g. ['nudity'] or ['Van Gogh'].")
    anchor: str | list[str] = Field(
        "", description="What erased concepts map to, e.g. 'a painting'. Only for methods that accept an anchor."
    )
    preserve: list[str] = Field(
        default_factory=list, description="Concepts to keep unchanged. Only for methods that accept them."
    )
    prompt_files: list[str] = Field(default_factory=list, max_length=0)  # never used; saved spec.json files contain it
    preset: str | None = Field(None, description="Named settings from the method's manifest, e.g. 'default'.")
    hparams: dict[str, Any] = Field(
        default_factory=dict, description="Method settings that override the preset; unknown names are rejected."
    )
    seed: int = Field(0, description="Random seed for training.")
    device: Literal["auto", "cpu", "cuda"] = Field("auto", description="Where to train; auto picks cuda if available.")
    out_dir: Path = Field(description="Folder for the result; written atomically with DONE.json, spec.json and run.log.")

    @field_validator("method")
    @classmethod
    def _non_empty_method(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("method must be non-empty")
        return s

    @field_validator("erase")
    @classmethod
    def _validate_erase(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("erase must contain at least one prompt")
        cleaned = [item.strip() for item in v]
        if any(not item for item in cleaned):
            raise ValueError("erase prompts must be non-empty strings")
        return v

    def single_anchor(self) -> str:
        """The anchor, for methods that map every erase concept to the same one."""
        anchors = [self.anchor] if isinstance(self.anchor, str) else self.anchor
        if len({a.strip() for a in anchors}) > 1:
            raise ValueError(f"method {self.method!r} uses one anchor for all erase concepts, got {len(anchors)}")
        return anchors[0] if anchors else ""


class PaperMeta(_StrictModel):
    arxiv: str | None = Field(default=None, pattern=r"^\d{4}\.\d{5}$")
    venue: str
    tables_used: list[str] = Field(default_factory=list)


class OriginalSource(_StrictModel):
    code_url: str | None = None
    commit: str | None = None
    licence: str
    checkpoints: list[str] = Field(default_factory=list)


class MethodEntry(_StrictModel):
    id: str
    name: str
    paper: PaperMeta
    family: Literal["closed_form", "finetune", "text_encoder", "gated_adapter", "inference_hook"]
    mechanism: str
    backbones: dict[str, str]
    accepts: dict[str, bool]
    output_kind: Literal["delta", "lora", "text_encoder", "hook_config"]
    hparam_defaults: dict[str, Any] = Field(default_factory=dict)
    presets: dict[str, dict[str, Any]] = Field(default_factory=dict)
    original: OriginalSource
    ported_from: list[str] = Field(default_factory=list)
    cost_card: dict[str, Any] = Field(default_factory=dict)
    status: Literal[
        "planned",
        "implemented",
        "selftest-pass",
        "equivalence-pass",
        "repro-pass",
        "repro-partial",
        "repro-fail",
    ]


class OutputFileInfo(_StrictModel):
    bytes: int
    sha256: str


class Done(_StrictModel):
    schema_version: str = "1.0"
    method: str
    spec: dict[str, Any]
    spec_sha256: str
    seeds: dict[str, Any]
    git_sha: str | None
    git_dirty_diff_sha256: str | None
    versions: dict[str, Any]
    base_component_sha256s: dict[str, str]
    output_files: dict[str, OutputFileInfo]
    device: str
    gpu_product: str | None
    gpu_count: int
    driver_version: str | None = None
    host: str
    pod_uid: str | None
    seconds: dict[str, float]
    peak_vram_gb: float
    metrics: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "failed"]
    error: str | None = None


def load_run_spec(path: str | Path) -> RunSpec:
    """Load and validate a RunSpec JSON file."""
    data = json.loads(Path(path).read_text())
    return RunSpec.model_validate(data)
