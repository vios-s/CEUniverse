# TRCE Stage 2 Validation Ledger

## 1. Upstream Provenance
- **Paper:** Chen et al., *TRCE: Trajectory-Regularized Concept Erasure*, ICCV 2025 (`arXiv:2503.07389`).
- **CEUniverse Implementation:** [trce_stage2.py](src/ceu/methods/trce_stage2.py), [trce_stage2.yaml](methods/trce_stage2.yaml).
- **Stage 1 + Stage 2 Composition:** Supports running Stage 1 ([trce_stage1.py](src/ceu/methods/trce_stage1.py)) inline or loading a saved `stage1_delta_dir`, keeping the pre-edit base UNet (`unet_ref`) for contrastive preference targets and the Stage-1 UNet (`unet_reg`) for early-trajectory generation and preservation regularization, while saving combined Stage-1 (`attn2.to_k/v`) + Stage-2 (`attn1`, `attn2.to_q`) keys in `edited.safetensors`.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Contrastive loss + optimizer parity:** Verified 2-step hinge + preservation loss matches `tests/reference/trce_stage2_reference.py` within `< 1e-6`.
- **Disjoint Stage-1/Stage-2 edit invariant:** Confirmed Stage 2 leaves Stage-1 `attn2.to_k`/`to_v` keys frozen relative to post-Stage-1 weights (`max_frozen_abs_diff == 0.0`) and leaves non-attention UNet weights untouched (`0.0` diff vs base).

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` (I2P / Ring-A-Bell / UnlearnDiffAtk) and `Van Gogh` (style erasure), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).
