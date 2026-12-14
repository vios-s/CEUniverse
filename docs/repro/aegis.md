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

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"attack_steps": 3, "iterations": 80, "lr": 1e-05}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `aegis` | 16.46% | 26.5318 | 34.00% / 74.00% | 28.9386 | 26.4922 | 164.96s | 27.14 GB |
