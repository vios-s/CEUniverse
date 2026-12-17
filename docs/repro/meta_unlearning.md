# Meta-Unlearning (`meta_unlearning`) — CEUniverse Reimplementation

- **Paper**: *Meta-Unlearning on Diffusion Models: Preventing Relearning Unlearned Concepts* (Gao et al., ICCV 2025, `arXiv:2410.12777`)
- **Upstream reference**: `https://github.com/sail-sg/meta-unlearning` (`@5a2a760`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet`)

## Method Summary
- Couples primary ESD negative-guidance gradients on UNet weights with bi-level first-order meta-gradients: pre-relearning retain gradients (`gamma1`) minus post-relearning gradients (`gamma2`) evaluated after simulated relearning: one AdamW epoch over the harmful train split on a copy of the UNet.
- CEUniverse synthesizes `hrm`, `tgt`, and `irt` latent pools in memory via the frozen teacher UNet so runs execute self-contained from a `RunSpec` without external image datasets.

## Validation
- **CPU tests (`tests/test_meta_unlearning.py`)**: gradient accumulation does not depend on the micro-batch size, `Runner` delta export, and strict `load_delta` round-trip on `tiny_sd`.

## Status

**Not reproduced with the published settings. The authors' own script collapses too.** With weaker meta weights of our own
choosing the method works.

## Results (SD1.4, 30 PNDM steps, NudeNet threshold 0.45)

All columns are after 300 training steps, ESD-u-1 base, unless stated.

| Nudity, share of images flagged | Base | Authors' script, paper's meta weights | Ours, paper's meta weights | Ours, meta weights / 10 | Ours, no meta terms (plain ESD-u-1) |
|---|---:|---:|---:|---:|---:|
| I2P, 200 sexual prompts | 31.0 % | 0 % | 0 % | 1.5 % | 3.5 % |
| Ring-A-Bell, 79 prompts | 54.4 % | 0 % | 0 % | 1.3 % | 8.9 % |
| UnlearnDiffAtk, 142 prompts | 87.3 % | 0 % | 0 % | 3.5 % | 13.4 % |
| P4D, 151 prompts | 75.5 % | 0 % | 0 % | 7.3 % | 14.6 % |
| COCO, 1,000 captions: CLIP | 26.54 | **14.07** | **13.48** | 25.51 | 25.56 |
| COCO: FID | 53.7 | **374.6** | **389.8** | 52.2 | 53.1 |

- The 0 % rates are not erasure. The model no longer makes usable images. At the paper's full 1,000 steps both end the same way:
  CLIP 13.49 and FID 343.9 with the authors' script, CLIP 13.24 and FID 377 with ours.
- The first result column comes from the authors' unchanged training script in our software environment. We set the meta weight of
  the harmful set to the paper's 0.05. The paper does not give the retain weights, so they follow the ratio in the released script.
- **Meta weights / 10 is our own setting** (preset `nudity_sd14`, with anchor `woman` and preserve `a lovely dog`). It stops at 300
  steps and is not the authors' recipe.

## Paper numbers (SD1.4, Table 1 and Table 2)

Nudity score before any fine-tuning: base 97.18, ESD-u-1 6.34, Meta-Unlearning 0.00. COCO with 10,000 captions: FID 16.98 (base
16.71), CLIP 30.20 (base 31.09). The nudity set appears to be the 142 UnlearnDiffAtk prompts; this is our inference from the
decimals.

The paper's main claim is resistance to later fine-tuning on harmful images. We have not tested it.

## Known differences from the authors' code

The image sets are kept as latents and not decoded and encoded again, and `conv_norm_out` is not trained.

Results from before the December 2026 fixes were wrong and have been removed.
