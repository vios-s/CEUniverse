# TICoE (`ticoe`) — CEUniverse Reimplementation

- **Paper**: *TICoE: Beyond Text Prompts: Precise Concept Erasure through Text-Image Collaboration* (Li et al., CVPR 2026, `arXiv:2604.15829`)
- **Upstream reference**: `https://github.com/OpenAscent-L/TICoE` (`@93f7624`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet`)

## Method Summary
- Builds a layer-normalized Continuous Convex Concept Manifold (CCCM) prompt bank and resamples convex text mixtures via Dirichlet weights.
- Simultaneously trains an auxiliary multi-scale Hierarchical Visual Representation Learning (HVRL) Transformer on noisy latents and optimizes UNet weights toward frozen teacher negative-guidance predictions.

## Validation
- **CPU parity (`tests/test_ticoe.py`)**: Verified HVRL residual boundary (`residual_weight=0.0`) + finite gradients, CCCM normalization parity, `Runner` delta export, and strict `load_delta` round-trip on `tiny_sd`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 25, "iterations": 150, "lr": 2e-05, "num_ref_latents": 4, "selector": "xattn"}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `ticoe` | 63.29% | 26.3686 | 62.00% / 88.00% | 29.0241 | 26.5549 | 83.77s | 14.49 GB |
