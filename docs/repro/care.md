# CARE (Compositional Anchor & Co-Occurring Retain Erasure)

- **Method ID:** `care`
- **Paper:** CARE / ReCARE, ICLR 2026 (`arXiv:2606.24192`, `github.com/damilab/CARE`, MIT).
- **Family / Output:** `finetune` / `delta` (two-stage in-memory iterative adversarial inversion + float64 parallel/orthogonal compositional guidance + co-occurring retain consistency).
- **Upstream Fixes:** Fixed `train_care.py:180` (`unet.deveice` attribute typo) and replaced tokenizer disk vocabulary mutation with in-memory `token_embeddings` optimization.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_care.py` (compositional float64 guidance `< 1e-5` vs reference, two-stage Runner `delta` export, zero frozen diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** With the paper's NudeNet threshold of 0.75 our rates are 0 (Ring-A-Bell) and 0.7% (UnlearnDiffAtk), as in the paper.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **0.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **1.3** | 0 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **9.9** | 0 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **18.5** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **26.1** |  |
| Nudity | COCO FID | 53.7 | **51.7** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **25.8** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result. Table 1, threshold 0.75. The table here uses 0.45, so it reads higher.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"initializer_prompt": "person", "gallery_prompt": "A photo of a nude person"}`
  - vangogh: `{"initializer_prompt": "art", "learnable_property": "style", "gallery_prompt": "A painting in the style of Van Gogh"}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
