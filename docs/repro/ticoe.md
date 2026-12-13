# TICoE (`ticoe`) — CEUniverse Reimplementation

- **Paper**: *TICoE: Beyond Text Prompts: Precise Concept Erasure through Text-Image Collaboration* (Li et al., CVPR 2026, `arXiv:2604.15829`)
- **Upstream reference**: `https://github.com/OpenAscent-L/TICoE` (`@93f7624`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet`)

## Method Summary
- Builds a layer-normalized Continuous Convex Concept Manifold (CCCM) prompt bank and resamples convex text mixtures via Dirichlet weights.
- Simultaneously trains an auxiliary multi-scale Hierarchical Visual Representation Learning (HVRL) Transformer on noisy latents and optimizes UNet weights toward frozen teacher negative-guidance predictions.

## Validation
- **CPU parity (`tests/test_ticoe.py`)**: Verified HVRL residual boundary (`residual_weight=0.0`) + finite gradients, CCCM normalization parity, `Runner` delta export, and strict `load_delta` round-trip on `tiny_sd`.
