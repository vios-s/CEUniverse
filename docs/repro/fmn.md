# FMN (Forget-Me-Not)

- **Method ID:** `fmn`
- **Paper:** Zhang et al., *"Forget-Me-Not: Learning to Forget in Text-to-Image Diffusion Models"*, CVPRW 2024 (`arXiv:2303.17591`).
- **Family / Output:** `finetune` / `delta` (cross-attention resteering minimizing the L2 norm of `attn2` attention probabilities on target concept tokens; optional in-memory TI stage without modifying tokenizer vocabulary).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_fmn.py` and `utils_fmn.py`, using `ceu.ops.attention.capture_differentiable_attention` and fixing two upstream bugs (`max_train_steps` / `lr_scheduler` `UnboundLocalError`, and un-incremented `global_step` infinite loop).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_fmn.py` (attention norm loss + `attn2` gradient parity `< 1e-6` vs reference controller, `use_ti=False/True` Runner checks) | Pass |
| Real-weight checkpoint audit | No reference FMN checkpoint present locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: partly reproduced.** Van Gogh is close to the reported value. Tench is hardly erased.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **14.0** | 10 |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.4** |  |
| Tench | Tench recognised (%) | 74.0 | **70.0** | 42 |
| Tench | Other nine classes recognised (%) | 76.0 | **70.7** |  |
| Tench | COCO CLIP, 1,000 captions | 26.5 | **26.1** |  |
| Tench | COCO FID | 53.7 | **53.5** |  |

- Paper values: Rows without attack in the UnlearnDiffAtk paper.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - vangogh: `{"prompt_templates": ["a photo in the style of {}"]}`
  - imagenette_tench: the defaults

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
