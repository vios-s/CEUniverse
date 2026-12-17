# SepME (`sepme`) — CEUniverse Reimplementation

- **Paper**: *Separable Multi-Concept Erasure from Diffusion Models* (Zhao et al., 2024, `arXiv:2402.05947`)
- **Upstream reference**: `https://github.com/AdvLearnLab/SRS-ME` (`@8596d7d`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet` `attn2.{to_k,to_v}.weight`)

## Method Summary
- Computes float64 SVD nullspace basis $B_c$ orthogonal to unconditional, anchor, preserve, and co-occurring concept embeddings (replacing upstream's slow symbolic `sympy` nullspace).
- Optimizes separable increments $\Delta W_c = P_c B_c$ minimizing inner-product directional alignment $\langle \epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing),\; \epsilon_0(x_t, c) - \epsilon_0(x_t, \varnothing) \rangle + \beta \|\Delta W\|_1$ across cross-attention K/V projections.

## Validation
- **CPU parity (`tests/test_sepme.py`)**: Exact nullspace orthogonality (`< 1e-11` residual on retain vectors), loss parity (`atol <= 1e-6`), multi-concept `Runner` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.

## GPU results (SD1.4, December 2026)

**Status: weak or not comparable.** Both concepts are only weakened. Other classes and image quality are kept.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **56.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.8** |  |
| Tench | Tench recognised (%) | 74.0 | **34.0** |  |
| Tench | Other nine classes recognised (%) | 76.0 | **75.1** |  |
| Tench | COCO CLIP, 1,000 captions | 26.5 | **26.5** |  |
| Tench | COCO FID | 53.7 | **53.4** |  |

- Paper values: The paper has no number for these tests.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - vangogh: the defaults
  - imagenette_tench: the defaults

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
