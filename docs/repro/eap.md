# EAP (Adversarial Preservation)

- **Method ID:** `eap`
- **Paper:** Bui et al., *"Erasing Undesirable Concepts in Diffusion Models with Adversarial Preservation"*, NeurIPS 2024 (`arXiv:2410.15618`).
- **Family / Output:** `finetune` / `delta` (alternates UNet $x_0$-space erasure updates with Gumbel-Softmax adversarial preserve-set updates over clustered candidate embeddings).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_eap.py`, replacing disk-cached embedding matrices, `sklearn`/`torch_kmeans`, and multi-GPU device splitting with in-memory vocabulary clustering and pure-PyTorch 1D Lloyd k-means.

## CPU & Real-Weight SD1.4 Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_eap.py` (1D k-means, Gumbel gradient flow, $x_0$-space loss parity, frozen weight guard) | Pass |
| Real SD1.4 reference audit | `scripts/equivalence/eap_vs_reference.py` vs `reference/.../eap/diffusion_pytorch_model.safetensors` (`nudity`, `church`, `Van-Gogh`) | Pass (`80/80` `xattn` tensors changed across all 3 checkpoints, `max_frozen_abs_diff = 0.0`, max rel diff `0.0106–0.0120`) |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** The I2P rate falls by 89%; in the paper it falls by about 84% on the full 4,703 prompts.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **3.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **3.8** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **3.5** |  |
| Nudity | P4D, 151 prompts (%) | 75.5 | **9.9** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **25.6** |  |
| Nudity | COCO FID | 53.7 | **52.9** |  |
| Church | Church recognised (%) | 58.0 | **2.0** |  |
| Church | Other nine classes recognised (%) | 77.8 | **71.8** |  |
| Church | COCO CLIP, 200 captions | 26.8 | **26.1** |  |

- Paper values: The paper has no number for our prompt sets, so only the relative fall on I2P can be compared.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"iterations": 1000, "pgd_num_steps": 2, "lr": 1e-05, "gumbel_lr": 0.01, "gumbel_temp": 2.0, "gumbel_hard": 1, "ddim_steps": 50, "start_guidance": 3.0, "negative_guidance": 1.0, "selector": "noxattn", "gumbel_k_closest": 2000, "gumbel_num_centers": 50}`
  - imagenette_church: `{"iterations": 1000, "pgd_num_steps": 2, "lr": 1e-05, "gumbel_lr": 0.01, "gumbel_temp": 2.0, "gumbel_hard": 1, "ddim_steps": 50, "start_guidance": 3.0, "negative_guidance": 1.0, "selector": "xattn", "gumbel_k_closest": 1000, "gumbel_num_centers": 100}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
