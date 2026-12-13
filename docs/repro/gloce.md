# GLoCE (Localized Concept Erasure via Gated Low-Rank Adaptation)

- **Method ID:** `gloce`
- **Paper:** Lee et al., *"GLoCE: Localized Concept Erasure for Text-to-Image Diffusion Models Using Training-Free Gated Low-Rank Adaptation"*, CVPR 2025 (`arXiv:2503.12356`).
- **Family / Output:** `gated_adapter` / `lora` (training-free activation covariance SVD factorization across surrogate, target, and anchor rollouts paired with a calibrated logistic subspace gate).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_gloce.py` (`SimpleSelectorOutProp`, `GLoCELayerOutProp`, covariance SVD, logistic gate calibration), implementing the missing forward activation-capture hooks and resolving `erase-eval`'s `NotImplementedError`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_gloce.py` (`GLoCELayerOutProp` gated output projection `< 1e-6` parity vs reference, SVD covariance + gate calibration Runner check, `max_frozen_abs_diff = 0.0`) | Pass |
| Real-weight checkpoint audit | No reference GLoCE checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (RAB `0.00%`, UDA `39.44%`), `Van Gogh`.
- **Pass Criteria:** UnlearnDiffAtk / Ring-A-Bell ASR ≤ paper reported value with COCO retention within `±0.015`.
