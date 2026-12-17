# ConceptPrune (`concept_prune`) — CEUniverse Reimplementation

- **Paper**: *ConceptPrune: Concept Editing in Diffusion Models via Skilled Neuron Pruning* (`arXiv:2405.19237`)
- **Upstream reference**: `https://github.com/ruchikachavhan/concept-prune` (`@72927d9`, no LICENSE file)
- **Family & Output**: `closed_form` / `delta` (`sd_unet` `*.ff.net.2.weight`)

## Method Summary
- Computes post-`GEGLU` normalized activation column norms for erased target prompts and retained base prompts across spaced DDIM timesteps.
- Scores neuron weights via Wanda contrast $S_{\text{target}} - S_{\text{base}} = |W| (A_{\text{target}} - A_{\text{base}})$, thresholding top `skill_ratio` skilled entries present in $\ge \text{select\_steps}$ timesteps and zeroing them in `ff.net.2.weight`.

## Validation
- **CPU parity (`tests/test_concept_prune.py`)**: Exact boolean mask parity against `reference_wanda_prune_mask`, verified UNet zero count increase and strict `load_delta` round-trip on `tiny_sd`.

## GPU results (SD1.4, December 2026)

**Status: partly reproduced.** Tench is erased completely, but the other nine classes fall much more than in the paper.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.3** |  |
| Tench | Tench recognised (%) | 74.0 | **0.0** | 0 |
| Tench | Other nine classes recognised (%) | 76.0 | **46.2** | 90.1 |
| Tench | COCO CLIP, 1,000 captions | 26.5 | **26.0** |  |
| Tench | COCO FID | 53.7 | **60.3** |  |

- Paper values: Table 3, on SD1.5 with 500 images per class; ours is SD1.4 with 50.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - vangogh: `{"concept_type": "pairs"}`
  - imagenette_tench: `{"concept_type": "pairs"}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
