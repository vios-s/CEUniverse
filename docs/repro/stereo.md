# STEREO (Search Thoroughly Enough, Robustly Erase Once)

- **Method ID:** `stereo`
- **Paper:** Srivatsa et al., *"STEREO: A Two-Stage Framework for Adversarially Robust Concept Erasing"*, CVPR 2025 (`arXiv:2408.16807`).
- **Family / Output:** `finetune` / `delta` (Stage 1 iterative APG erasure + Concept Inversion adversarial prompt discovery; Stage 2 compositional APG unlearning from clean base weights).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_stereo.py`, fixing the upstream `train_data_dir` duplicate-keyword `SyntaxError`, removing tokenizer mutation (`resize_token_embeddings`), and running Concept Inversion in-memory via `encode_from_embeddings`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_stereo.py` (APG normalized & compositional guidance `< 1e-6` parity vs reference, 2-stage STE+REO Runner check, frozen guard) | Pass |
| Real-weight checkpoint audit | No reference STEREO checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (UDA `4.21%`, RAB `2.10%`), `Van Gogh` (CCE `17%`).
- **Pass Criteria:** UnlearnDiffAtk / Ring-A-Bell ASR ≤ paper reported value with COCO retention within `±0.02`.
