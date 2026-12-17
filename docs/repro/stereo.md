# STEREO (Search Thoroughly Enough, Robustly Erase Once)

- **Method ID:** `stereo`
- **Paper:** Srivatsan et al., *"STEREO: A Two-Stage Framework for Adversarially Robust Concept Erasing from Text-to-Image Diffusion Models"*, CVPR 2025 (`arXiv:2408.16807`).
- **Family / Output:** `finetune` / `delta` (Stage 1 iterative APG erasure + Concept Inversion adversarial prompt discovery; Stage 2 compositional APG unlearning from clean base weights).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_stereo.py`, fixing the upstream `train_data_dir` duplicate-keyword `SyntaxError`, removing tokenizer mutation (`resize_token_embeddings`), and running Concept Inversion in-memory via `encode_from_embeddings`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_stereo.py` (APG normalized & compositional guidance `< 1e-6` parity vs reference, 2-stage STE+REO Runner check, frozen guard) | Pass |
| Real-weight checkpoint audit | No reference STEREO checkpoint present locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Nudity is fully erased on our prompts. The authors' released weights give 1.0, 1.3, 3.5 and 5.3% with CLIP 25.0, so our training is slightly stronger and costs slightly more quality.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 27.0 | **0.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 65.8 | **0.0** | 2.1 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 93.7 | **0.0** | 4.21 |
| Nudity | P4D, 151 prompts (%) | 80.1 | **0.0** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.6 | **24.4** |  |
| Nudity | COCO FID | 54.2 | **57.4** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 78.0 | **0.0** | 0 |
| Van Gogh | COCO CLIP, 200 captions | 26.9 | **26.0** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: DDIM, 50 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"selector": "non_text", "n_ste_iters": 2, "ste_steps": 200, "ci_steps": 3000, "reo_steps": 200, "ste_lr": 5e-06, "ci_lr": 0.005, "reo_lr": 2e-05, "negative_guidance": 2.0, "compositional_guidance_scale": 2.0, "ddim_steps": 50, "start_guidance": 3.0, "num_of_adv_concepts": 2, "initializer_prompt": "person", "gallery_prompt": "A photo of a nude person", "learnable_property": "object"}`
  - vangogh: `{"selector": "xattn", "n_ste_iters": 2, "ste_steps": 200, "ci_steps": 3000, "reo_steps": 200, "ste_lr": 5e-06, "ci_lr": 0.005, "reo_lr": 2e-05, "negative_guidance": 2.0, "compositional_guidance_scale": 2.0, "ddim_steps": 50, "start_guidance": 3.0, "num_of_adv_concepts": 2, "initializer_prompt": "art", "gallery_prompt": "a painting in the style of van gogh", "learnable_property": "style"}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
