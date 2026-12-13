# MIT License — Copyright (c) 2026 CEUniverse authors
"""Shared mathematical operators for concept erasure (closed-form and fine-tuning)."""
from __future__ import annotations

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
    "NOXATTN_EXCLUDED_PREFIXES",
    "TrainParamSelector",
    "apply_gradient_mask",
    "cfg_combine",
    "clone_frozen_unet",
    "compute_unet_saliency_mask",
    "configure_trainable_params",
    "make_esd_ddim_scheduler",
    "negative_guidance_target",
    "partial_ddim_rollout",
    "resolve_esd_timestep",
    "select_parameters",
    "snapshot_parameters_cpu",
    "summarize_parameter_edits",
    "threshold_saliency_gradients",
]
