# AEGIS (Adversarial Unlearning with Dynamic Gradient Regularization)

- **Method ID:** `aegis`
- **Paper:** Li et al., *"AEGIS: Adversarial Unlearning with Dynamic Gradient Regularization"*, ICLR 2026 (`arXiv:2602.06771`).
- **Family / Output:** `finetune` / `delta` (soft-prompt attack + Dynamic Gradient Regularization projecting conflicting gradients orthogonally away from base parameter drift without external retain data).
- **Ported / Clean-Room Source:** Clean-room port of `third_party/AEGIS/train-scripts/AEGIS.py` (CC-BY-4.0) from CompVis `ldm` to `diffusers` `SDUNetBackbone`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_aegis.py` (multi-step GP DGR gradient projection `< 1e-6` parity vs reference, soft-prompt attack + DGR Runner check, frozen guard) | Pass |
| Real-weight checkpoint audit | No local AEGIS checkpoint present | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (P4D `12.06%`, UDA `8.45%`, RAB `3.52%`), `Van Gogh`.
- **Pass Criteria:** UnlearnDiffAtk / P4D / Ring-A-Bell ASR ≤ paper reported value with COCO retention within `±0.015`.
