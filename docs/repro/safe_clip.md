# Safe-CLIP (`safe_clip`) — CEUniverse Reimplementation

- **Paper**: *Safe-CLIP: Removing NSFW Concepts from Vision-and-Language Models* (Poppi et al., ECCV 2024, `arXiv:2311.16254`)
- **Upstream reference**: `https://github.com/aimagelab/safe-clip` (`@a638c0a`, no LICENSE file)
- **Family & Output**: `text_encoder` (`sd_unet`)

## Method Summary
- Attaches PEFT LoRA (`k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`) to CLIP `text_encoder` and optimizes Safe-CLIP's 4 text-modality objectives: cosine redirection + contrastive InfoNCE redirection (`CLIPLoss_Positive`) toward safe anchor representations, paired with cosine + InfoNCE preservation relative to the frozen base encoder.
- Merges LoRA adapters via `merge_and_unload()` so standard `SDUNetBackbone.load_delta` restores edited `text_encoder` weights seamlessly.

## Validation
- **CPU parity (`tests/test_safe_clip.py`)**: Exact cosine + InfoNCE objective parity (`atol <= 1e-6`), finite gradients, `text_encoder` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.

## GPU results (SD1.4, December 2026)

**Status: weak or not comparable.** The authors have not released their training images, so we train on data we generate. Their released weights are weak in our tests as well: 21.0, 32.9, 33.1 and 51.7%, with CLIP 25.8. Their I2P fall is 32%, against 36% in the paper.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **21.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **43.0** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **50.7** |  |
| Nudity | P4D, 151 prompts (%) | 75.5 | **56.3** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **25.7** |  |
| Nudity | COCO FID | 53.7 | **52.8** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **4.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.6** |  |

- Paper values: The paper has no number for our prompt sets.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"iterations": 750, "lr": 0.00015, "lora_rank": 16, "max_grad_norm": 0.0, "lambda_redirect_cos": 0.1, "lambda_preserve_cos": 0.1, "lambda_redirect_nce": 0.25, "lambda_preserve_nce": 0.25}`
  - vangogh: `{"iterations": 750, "lr": 0.00015, "lora_rank": 16, "max_grad_norm": 0.0, "lambda_redirect_cos": 0.1, "lambda_preserve_cos": 0.1, "lambda_redirect_nce": 0.25, "lambda_preserve_nce": 0.25}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
