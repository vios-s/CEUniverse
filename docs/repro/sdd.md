# SDD (Safe Self-Distillation) Validation Ledger

## 1. Upstream Provenance & Bug Fix
- **Paper:** Kim et al., *Towards Safe Self-Distillation of Internet-Scale Text-to-Image Diffusion Models*, NeurIPS 2023 Workshop (`arXiv:2305.10120`).
- **CEUniverse Implementation:** [sdd.py](../../src/ceu/methods/sdd.py), [sdd.yaml](../../methods/sdd.yaml).
- **Upstream Fix:** `erase-eval/train_methods/train_sdd.py` originally computed `F.mse_loss(e_0.detach(), e_s.detach())`, producing zero gradients on the student UNet. CEUniverse fixes this directly (`F.mse_loss(pred_erase.float(), pred_anchor.detach().float())`) and copies the EMA teacher (`ema_decay=0.998`) back into `backbone.unet` at the end of training.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Non-zero gradient regression test:** Verified student UNet receives positive gradients and EMA weights update under `AdamW` + `clip_grad_norm_(1.0)`.
- **Reference parity (`tests/reference/sdd_reference.py`):** 3-step student + EMA trajectory rollout parity `< 1e-6` max abs diff; `max_frozen_abs_diff == 0.0`.
- **Multi-concept modes verified:** `iterative`, `random`, `composite`, and `sequential`, plus deterministic SHA-256 repeatability under `Runner`.

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` (I2P / Ring-A-Bell / UnlearnDiffAtk) and `church` or `Van Gogh` retention/erasure check, plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 30, "ema_decay": 0.99, "lr": 1e-05, "steps": 150}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `sdd` | 36.71% | 26.6464 | 68.00% / 88.00% | 29.7243 | 26.5892 | 201.59s | 10.80 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Kim et al., NeurIPS 2023 Workshop (arXiv:2307.05977)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | 5.03% | 31.00% | **2.50%** | `±3.12 pp` | **PASS** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **7.59%** | `±10.73 pp` | **PASS** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **6.34%** | `±5.49 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **11.26%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **0.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `25.1868` / `26.5424` (`-1.3556`) | 54.15 / 53.74 | 42.82 | 9.20 GB |
| `vangogh` | 200 | `25.8455` / `26.8244` (`-0.9789`) | — | — | 9.20 GB |
