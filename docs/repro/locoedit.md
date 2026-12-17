# LocoEdit / LocoGen (Localized Closed-Form Editing)

- **Method ID:** `locoedit`
- **Paper:** Basu et al., *"On Mechanistic Knowledge Localization in Text-to-Image Generative Models"*, ICML 2024 (`arXiv:2405.01008`).
- **Family / Output:** `closed_form` / `delta` (ridge closed-form mapping of last-subject-token prompt augmentations to neutral anchor token embeddings over a contiguous localized subset of `attn2.{to_k, to_v}` layers).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_locogen.py` using `torch.linalg.solve` in `float64` and dynamic window clamping for smaller models.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_locoedit.py` (ridge solve `< 1e-9` parity vs reference matrix inverse formula, localized-window `max_frozen_abs_diff = 0.0`) | Pass |
| Real-weight checkpoint audit | No local LocoEdit checkpoint present | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: weak or not comparable.** Van Gogh drops clearly, tench not at all.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **24.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.7** |  |
| Tench | Tench recognised (%) | 74.0 | **88.0** |  |
| Tench | Other nine classes recognised (%) | 76.0 | **73.3** |  |
| Tench | COCO CLIP, 1,000 captions | 26.5 | **26.3** |  |
| Tench | COCO FID | 53.7 | **54.5** |  |

- Paper values: The paper has no number for these tests.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - vangogh: `{"seq": 4, "reg_key": 0.01, "use_eos": false, "concept_type": "style", "start_loc": 8}`
  - imagenette_tench: `{"seq": 4, "reg_key": 0.01, "use_eos": false, "concept_type": "object", "start_loc": 6}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
