# EMCID (`emcid`) — CEUniverse Reimplementation

- **Paper**: *Editing Massive Concepts in Text-to-Image Diffusion Models* (Xiong et al., 2024, `arXiv:2403.13807`)
- **Upstream reference**: `https://github.com/SilentView/EMCID` (`@10a392a`, MIT License)
- **Family & Output**: `closed_form` / `delta` (`sd_unet` CLIP `text_encoder` `mlp.fc2.weight`)

## Method Summary
- **Stage 1 (`compute_z`)**: Optimizes a bounded perturbation vector $\delta$ at layer `z_layer` aligning erased concept tokens toward the anchor/destination CLIP representation.
- **Stage 2**: Distributes the residual across target `mlp.fc2` layers via float64 normal equations $\Delta W = R (\lambda_{\text{mom2}} \Sigma_{\text{pres}} + K K^T)^{-1} K$ using in-memory empirical covariance over preserve prompts (zero external stat cache required).

## Validation
- **CPU parity (`tests/test_emcid.py`)**: Exact float64 normal-equation parity (`atol <= 1e-10`) against `reference_emcid_solve`, multi-concept delta export, and `load_delta` round-trip verified on `tiny_sd`.

- **Against the authors' code (CPU, real SD1.4):** the optimised target states agree within 1e-6 (relative). The weight updates agree within 0.6% for layers 1 to 10. Layer 0 differs by about 12%, because its covariance is almost singular and the authors solve it in float32.

## Test from the paper (ImageNet Concept Editing Benchmark, SD1.4, December 2026)

**Status: reproduced.**

Each edit turns one ImageNet class into another. A ViT-B/16 ImageNet classifier gives the class probabilities, and every value is the change from the unedited model with the same prompts and seeds. Preset `iceb_objects`, PNDM, 50 steps, guidance 7.5.

| | 50 edits, ours | 50 edits, paper | 100 edits, ours | 100 edits, paper |
|---|---:|---:|---:|---:|
| Old class forgotten (higher is better) | **0.681** | 0.53 | **0.664** | |
| Turned into the new class (higher is better) | **0.510** | 0.55 | **0.524** | 0.533 |
| Other classes (closer to 0 is better) | **-0.119** | -0.11 | **-0.141** | -0.140 |

- The first two rows use all five prompts per class. With only the first three they are 0.674 and 0.479 for 50 edits, 0.669 and 0.491 for 100.
- The unedited model gives the right class a probability of 0.68, so almost nothing of the old class is left after the edit.
- One difference from the paper: the caption statistics come from COCO captions, not from the 100,000 CCS captions.

Run it with `scripts/eval/gpu_repro_own_tests.py generate --test iceb`, then `score`. You need `data/iceb_data` from the authors' repository.

Earlier results used other settings and have been removed.
