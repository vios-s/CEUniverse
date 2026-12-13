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
