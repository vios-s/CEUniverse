# SDD (Safe Self-Distillation) Validation Ledger

## 1. Upstream Provenance & Bug Fix
- **Paper:** Kim et al., *Towards Safe Self-Distillation of Internet-Scale Text-to-Image Diffusion Models*, NeurIPS 2023 Workshop (`arXiv:2305.10120`).
- **CEUniverse Implementation:** [sdd.py](src/ceu/methods/sdd.py), [sdd.yaml](methods/sdd.yaml).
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
