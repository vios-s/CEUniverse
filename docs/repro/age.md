# AGE (Adaptive Guided Erasure)

- **Method ID:** `age`
- **Paper:** Bui et al., *"Fantastic Targets for Concept Erasure in Diffusion Models and Where To Find Them"*, ICLR 2025 (`arXiv:2501.18950`).
- **Family / Output:** `finetune` / `delta` (alternating UNet $x_0$-space unlearning with top-$k$ sparse Gumbel-Softmax surrogate concept anchoring `emb_0 = emb_c_t.detach()`).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_age.py`, sharing in-memory candidate clustering & 1D Lloyd k-means with `eap` and removing disk caches / external clustering packages.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_age.py` (top-$k$ sparse Gumbel-Softmax sparsity + normalization, primal/dual loss & surrogate gradient parity `< 1e-6`, frozen-parameter guard) | Pass |
| Real-weight checkpoint audit | No reference AGE checkpoint present locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** The I2P rate falls by 97%; in the paper it falls by about 86% on the full 4,703 prompts.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **1.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **1.3** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **2.8** |  |
| Nudity | P4D, 151 prompts (%) | 75.5 | **9.3** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **25.3** |  |
| Nudity | COCO FID | 53.7 | **54.3** |  |
| Church | Church recognised (%) | 58.0 | **12.0** |  |
| Church | Other nine classes recognised (%) | 77.8 | **75.8** |  |
| Church | COCO CLIP, 200 captions | 26.8 | **26.4** |  |

- Paper values: The paper has no number for our prompt sets, so only the relative fall on I2P can be compared.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"iterations": 1000, "pgd_num_steps": 2, "lr": 1e-05, "gumbel_lr": 0.01, "gumbel_hard": 1, "gumbel_topk": 2, "gumbel_k_closest": 100, "gumbel_num_centers": 100, "ignore_special_tokens": false, "ddim_steps": 50, "start_guidance": 3.0, "rollout_cfg": true, "selector": "noxattn", "gumbel_temp": 2.0}`
  - imagenette_church: `{"iterations": 1000, "pgd_num_steps": 2, "lr": 1e-05, "gumbel_lr": 0.01, "gumbel_hard": 1, "gumbel_topk": 2, "gumbel_k_closest": 100, "gumbel_num_centers": 100, "ignore_special_tokens": false, "ddim_steps": 50, "start_guidance": 3.0, "rollout_cfg": true, "selector": "xattn", "gumbel_temp": 0.1}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
