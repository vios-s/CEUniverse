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

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 30, "iterations": 120, "lr": 1e-05, "pgd_steps": 3}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `race` | 43.04% | 26.4631 | 34.00% / 70.00% | 28.2672 | 26.5170 | 194.90s | 10.64 GB |
