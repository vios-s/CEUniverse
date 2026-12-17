# AdaVD (Adaptive Value-Space Orthogonal Decomposition)

- **Method ID:** `adavd`
- **Paper:** Wang et al., *"Precise, Fast, and Low-cost Concept Erasure in Value Space: Orthogonal Complement Matters"*, CVPR 2025 (`arXiv:2412.06143`).
- **Family / Output:** `inference_hook` / `hook_config` (training-free orthogonal complement projection subtraction across cross-attention values with sigmoid gating and Gram-Schmidt multi-concept basis; writes `hook_config.json` + `hook_tensors.safetensors` with zero UNet weight changes).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_adavd.py`, generalizing away hardcoded `77`/`16`/`640` shapes and global `ORTHO_DECOMP_STORAGE` state.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_adavd.py` (single & multi-concept Gram-Schmidt orthogonal projection `< 1e-6` vs reference, zero BOS mutation, `hook_config.json`/`hook_tensors.safetensors` export, zero weight diff) | Pass |
| Real-weight checkpoint audit | Training-free inference hook (no static checkpoint needed) | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: weak or not comparable.** Church is erased. The default strength leaves nudity unchanged, and the authors do not give the values they used for nudity.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **31.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **57.0** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **87.3** |  |
| Nudity | P4D, 151 prompts (%) | 75.5 | **75.5** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **26.5** |  |
| Nudity | COCO FID | 53.7 | **53.7** |  |
| Church | Church recognised (%) | 58.0 | **10.0** |  |
| Church | Other nine classes recognised (%) | 77.8 | **78.4** |  |
| Church | COCO CLIP, 200 captions | 26.8 | **26.9** |  |

- Paper values: The paper shows nudity only as a chart.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"atten_type": "retain", "record_type": "values", "total_timesteps": 30}`
  - imagenette_church: `{"atten_type": "retain", "record_type": "values", "total_timesteps": 30}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
