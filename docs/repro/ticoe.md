# TICoE (`ticoe`) — CEUniverse Reimplementation

- **Paper**: *TICoE: Beyond Text Prompts: Precise Concept Erasure through Text-Image Collaboration* (Li et al., CVPR 2026, `arXiv:2604.15829`)
- **Upstream reference**: `https://github.com/OpenAscent-L/TICoE` (`@93f7624`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet`)

## Method Summary
- Builds a layer-normalized Continuous Convex Concept Manifold (CCCM) prompt bank and resamples convex text mixtures via Dirichlet weights.
- Simultaneously trains an auxiliary multi-scale Hierarchical Visual Representation Learning (HVRL) Transformer on noisy latents and optimizes UNet weights toward frozen teacher negative-guidance predictions.

## Validation
- **CPU parity (`tests/test_ticoe.py`)**: Verified HVRL residual boundary (`residual_weight=0.0`) + finite gradients, CCCM normalization parity, `Runner` delta export, and strict `load_delta` round-trip on `tiny_sd`.

## GPU results (SD1.4, December 2026)

**Status: weak or not comparable.** Nudity is only partly erased and stays above the paper's values.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **20.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **51.9** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **54.9** | 42 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **72.2** | 40 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **26.4** |  |
| Nudity | COCO FID | 53.7 | **51.6** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **20.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.4** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"selector": "full", "iterations": 500, "lr": 1e-05, "num_ref_latents": 200, "ddim_steps": 50, "prompt_resample_interval": 200}`
  - vangogh: `{"selector": "full", "iterations": 500, "lr": 1e-05, "num_ref_latents": 200, "ddim_steps": 50, "prompt_resample_interval": 200}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
