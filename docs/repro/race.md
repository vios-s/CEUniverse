# RACE (Robust Adversarial Concept Erasure)

- **Method ID:** `race`
- **Paper:** Kim et al., *"RACE: Robust Adversarial Concept Erasure for Secure Text-to-Image Diffusion Model"*, ECCV 2024 (`arXiv:2405.16341`).
- **Family / Output:** `finetune` / `delta` (UNet fine-tuning under bounded PGD attacks in text-embedding space with optional L1 weight Lasso regularization).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_race.py` with seeded PGD perturbations and dynamic tensor resolution.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_race.py` (PGD epsilon/clamp bound verification, Lasso loss & gradient parity `< 1e-6`, frozen-parameter guard) | Pass |
| Real-weight checkpoint audit | No reference RACE checkpoint present locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Erasure is strong. The cost is a CLIP drop of about 2.8 points on the nudity model.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **2.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **5.1** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **5.6** | 47 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **13.2** | 49 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **23.7** |  |
| Nudity | COCO FID | 53.7 | **57.0** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** | 4 |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **25.6** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"selector": "noxattn"}`
  - vangogh: `{"selector": "xattn"}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
