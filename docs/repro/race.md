# RACE (Robust Adversarial Concept Erasure)

- **Method ID:** `race`
- **Paper:** Kim et al., *"RACE: Robust Adversarial Concept Erasure for Secure Text-to-Image Diffusion Model"*, ECCV 2024 (`arXiv:2405.16341`).
- **Family / Output:** `finetune` / `delta` (UNet fine-tuning under bounded PGD attacks in text-embedding space with optional L1 weight Lasso regularization).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_race.py` with seeded PGD perturbations and dynamic tensor resolution.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_race.py` (PGD epsilon/clamp bound verification, Lasso loss & gradient parity `< 1e-6`, frozen-parameter guard) | Pass |
| Real-weight checkpoint audit | No reference RACE checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (UDA `0.47`, P4D `0.49`), `Van Gogh`.
- **Pass Criteria:** UnlearnDiffAtk / P4D ASR ≤ paper reported value with COCO retention within `±0.02`.
