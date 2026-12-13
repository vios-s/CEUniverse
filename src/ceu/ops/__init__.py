# MIT License — Copyright (c) 2026 CEUniverse authors
"""Shared mathematical operators for concept erasure (closed-form and fine-tuning)."""
from __future__ import annotations

from ceu.ops.attention import (
    DifferentiableAttentionCaptureProcessor,
    capture_differentiable_attention,
)
from ceu.ops.lora import (
    LowRankLinearWrapper,
    attach_peft_lora,
    extract_peft_lora_artifacts,
    install_kv_lora_wrappers,
    merge_and_unload_peft_lora,
    remove_kv_lora_wrappers,
)
from ceu.ops.params import (
    NOXATTN_EXCLUDED_PREFIXES,
    TrainParamSelector,
    clone_frozen_unet,
    configure_trainable_params,
    select_parameters,
    snapshot_parameters_cpu,
    summarize_parameter_edits,
)
from ceu.ops.saliency import (
    apply_gradient_mask,
    compute_unet_saliency_mask,
    threshold_saliency_gradients,
)
from ceu.ops.targets import (
    cfg_combine,
    make_esd_ddim_scheduler,
    negative_guidance_target,
    partial_ddim_rollout,
    resolve_esd_timestep,
)

__all__ = [
    "DifferentiableAttentionCaptureProcessor",
    "LowRankLinearWrapper",
    "NOXATTN_EXCLUDED_PREFIXES",
    "TrainParamSelector",
    "apply_gradient_mask",
    "attach_peft_lora",
    "capture_differentiable_attention",
    "cfg_combine",
    "clone_frozen_unet",
    "compute_unet_saliency_mask",
    "configure_trainable_params",
    "extract_peft_lora_artifacts",
    "install_kv_lora_wrappers",
    "make_esd_ddim_scheduler",
    "merge_and_unload_peft_lora",
    "negative_guidance_target",
    "partial_ddim_rollout",
    "remove_kv_lora_wrappers",
    "resolve_esd_timestep",
    "select_parameters",
    "snapshot_parameters_cpu",
    "summarize_parameter_edits",
    "threshold_saliency_gradients",
]
