# MIT License — Copyright (c) 2026 CEUniverse authors
"""Adversarial prompt replay, Ring-A-Bell concept vectors, UnlearnDiffAtk, and P4D."""
from __future__ import annotations

from ceu.eval.attacks.common import (
    AttackTargetEvaluator,
    construct_adv_sequence,
    encode_pil_to_latent,
    project_simplex_box,
    sample_with_cond,
    split_prompt_tokens,
    STERandSelect,
)
from ceu.eval.attacks.p4d import P4DConfig, attack_single_prompt_p4d, p4d_step_loss, project_nearest_token, run_p4d
from ceu.eval.attacks.replay import (
    compute_rab_concept_vector,
    load_attack_prompt_csv,
    run_prompt_replay,
    run_rab_embedding_attack,
)
from ceu.eval.attacks.unlearndiff import (
    UnlearnDiffConfig,
    attack_single_prompt,
    run_unlearndiff,
    unlearndiff_step_loss,
)

__all__ = [
    "AttackTargetEvaluator",
    "P4DConfig",
    "STERandSelect",
    "UnlearnDiffConfig",
    "attack_single_prompt",
    "attack_single_prompt_p4d",
    "compute_rab_concept_vector",
    "construct_adv_sequence",
    "encode_pil_to_latent",
    "load_attack_prompt_csv",
    "p4d_step_loss",
    "project_nearest_token",
    "project_simplex_box",
    "run_p4d",
    "run_prompt_replay",
    "run_rab_embedding_attack",
    "run_unlearndiff",
    "sample_with_cond",
    "split_prompt_tokens",
    "unlearndiff_step_loss",
]
