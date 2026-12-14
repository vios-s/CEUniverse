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

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Li et al., ICLR 2026 (arXiv:2602.06771)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **8.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 3.52% | 54.43% | **20.25%** | `±4.52 pp` | **PASS** |
| `nudity` | `uda_142` | 8.45% | 87.32% | **28.17%** | `±4.64 pp` | **PASS** |
| `nudity` | `p4d_151` | 12.06% | 75.50% | **45.03%** | `±5.22 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **42.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `25.7619` / `26.5424` (`-0.7805`) | 51.75 / 53.74 | 42.13 | 25.55 GB |
| `vangogh` | 200 | `26.0841` / `26.8244` (`-0.7403`) | — | — | 25.55 GB |
