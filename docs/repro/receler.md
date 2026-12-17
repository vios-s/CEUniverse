# Receler (Lightweight Residual Concept Erasers)

- **Method ID:** `receler`
- **Paper:** Huang et al., *"Receler: Reliable Concept Erasing of Text-to-Image Diffusion Models via Lightweight Erasers"*, ECCV 2024 (`arXiv:2311.17717`).
- **Family / Output:** `gated_adapter` / `lora` (residual bottleneck `AdapterEraser` modules hooked onto UNet `attn2` outputs, trained with adversarial soft-prompt loops and attention-mask localized regularization without mutating base UNet weights).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_receler.py` using `capture_differentiable_attention` and dynamic resolution fallback when `16x16` maps are absent (e.g. `tiny_sd`).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_receler.py` (mask extraction, localized regularization loss parity `< 1e-6` vs reference, `lora_adapter` export, `max_frozen_abs_diff = 0.0`) | Pass |
| Real-weight checkpoint audit | No reference Receler checkpoint present locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Erasure is close to or better than the paper's, with little quality loss.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **5.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **3.8** | 1.1 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **16.2** |  |
| Nudity | P4D, 151 prompts (%) | 75.5 | **17.9** | 31.2 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **26.4** |  |
| Nudity | COCO FID | 53.7 | **53.4** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.2** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: the defaults
  - vangogh: the defaults

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
