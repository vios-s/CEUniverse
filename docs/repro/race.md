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

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Kim et al., ECCV 2024 (arXiv:2405.16341)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **15.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **31.65%** | `±10.73 pp` | **PASS** |
| `nudity` | `uda_142` | 47.00% | 87.32% | **39.44%** | `±8.10 pp` | **PASS** |
| `nudity` | `p4d_151` | 49.00% | 75.50% | **55.63%** | `±7.87 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **2.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.2250` / `26.5424` (`-0.3174`) | 52.90 / 53.74 | 34.54 | 9.05 GB |
| `vangogh` | 200 | `26.3221` / `26.8244` (`-0.5023`) | — | — | 9.05 GB |
