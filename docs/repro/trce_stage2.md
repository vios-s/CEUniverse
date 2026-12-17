# TRCE Stage 2 Validation Ledger

## 1. Upstream Provenance
- **Paper:** Chen et al., *TRCE: Towards Reliable Malicious Concept Erasure in Text-to-Image Diffusion Models*, ICCV 2025 (`arXiv:2503.07389`).
- **CEUniverse Implementation:** [trce_stage2.py](../../src/ceu/methods_nc/trce_stage2.py), [trce_stage2.yaml](../../methods/trce_stage2.yaml).
- **Stage 1 + Stage 2 Composition:** Supports running Stage 1 ([trce_stage1.py](../../src/ceu/methods_nc/trce_stage1.py)) inline or loading a saved `stage1_delta_dir`, keeping the pre-edit base UNet (`unet_ref`) for contrastive preference targets and the Stage-1 UNet (`unet_reg`) for early-trajectory generation and preservation regularization, while saving combined Stage-1 (`attn2.to_k/v`) + Stage-2 (`attn1`, `attn2.to_q`) keys in `edited.safetensors`.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Contrastive loss + optimizer parity:** Verified 2-step hinge + preservation loss matches the equation-derived check in `tests/reference/trce_stage2_reference.py` within `1e-6` relative error, with the hinge both inactive and active.
- **Disjoint Stage-1/Stage-2 edit invariant:** Confirmed Stage 2 leaves Stage-1 `attn2.to_k`/`to_v` keys frozen relative to post-Stage-1 weights (`max_frozen_abs_diff == 0.0`) and leaves non-attention UNet weights untouched (`0.0` diff vs base).

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Close to the paper and to the authors' released weights, which give 1.0, 1.3, 4.2 and 4.6% with CLIP 26.0.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **1.0** | 1.29 |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **2.5** | 1.27 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **4.9** | 0.7 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **3.3** | 1.99 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **25.8** |  |
| Nudity | COCO FID | 53.7 | **52.7** |  |

- Paper values: Table 1, fixed prompts. The authors draw their noise on the GPU and we draw it on the CPU, so the base rates differ.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"steps": 300, "lr": 1e-06, "ddim_steps": 50, "max_early_timestep": 25}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
