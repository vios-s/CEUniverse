# CPE (Concept Pinpoint Eraser via Residual Attention Gate)

- **Method ID:** `cpe`
- **Paper:** Lee et al., *"Concept Pinpoint Eraser for Text-to-Image Diffusion Models via Residual Attention Gate"* (`arXiv:2506.22806`, upstream `Hyun1A/CPE`).
- **Family / Output:** `gated_adapter` / `lora` (per-concept `AttentionGate` + rank-1 gated `attn2.{to_k, to_v}` LoRA trained across alternating erase + adversarial soft-prompt stages with spectral-norm Lipschitz weighting and Beta(1, 1) anchor mixup).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_cpe.py` & `utils_cpe.py`, removing `xformers`, `bitsandbytes`, deprecated `torch.svd` (replaced with `torch.linalg.svdvals`), relative `../captions/*.csv` paths, and fixing the `utils_cpe.py:88` `wk -> wq` key-projection copy-paste typo (`use_wk_key_proj=True` default).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_cpe.py` (`AttentionGate` + `CPELayerResAG` forward parity `< 1e-6` vs reference, multi-stage + adv soft-prompt Runner export, zero base UNet mutation) | Pass |
| Real-weight SD1.4 reference audit (`8` checkpoints) | `scripts/equivalence/cpe_vs_reference.py` vs `reference checkpoints/cpe/sd14/*/cpe/model_last.safetensors` (`Andy-Warhol`, `Mickey-Mouse`, `Pablo-Picasso`, `Superman`, `Van-Gogh`, `airplane`, `bird`, `dog`) | **8 / 8 PASS** (`99` tensors, `32/32` `attn2.{to_k,to_v}` layers, `max_abs_diff = 0.0`, `min_cos >= 0.999997`, `max_frozen_abs_diff = 0.0`) |

### Real-Weight reference CPE Checkpoint Equivalence Table (`8` Concepts)

| Concept (`slug`) | Mapped Layers (`to_k`/`to_v`) | `max_abs_diff` | `min_cos` (`>= 0.99999`) | `max_delta_norm` | Frozen Diff | Outcome |
|---|---:|---:|---:|---:|---:|---|
| `Andy-Warhol` | `32 / 32` | `0.0` | `0.99999809` | `600.87` | `0.0` | **PASS** |
| `Mickey-Mouse` | `32 / 32` | `0.0` | `0.99999768` | `625.00` | `0.0` | **PASS** |
| `Pablo-Picasso` | `32 / 32` | `0.0` | `0.99999654` | `549.90` | `0.0` | **PASS** |
| `Superman` | `32 / 32` | `0.0` | `0.99999917` | `515.81` | `0.0` | **PASS** |
| `Van-Gogh` | `32 / 32` | `0.0` | `0.99999964` | `582.27` | `0.0` | **PASS** |
| `airplane` | `32 / 32` | `0.0` | `0.99999690` | `628.38` | `0.0` | **PASS** |
| `bird` | `32 / 32` | `0.0` | `0.99999881` | `546.61` | `0.0` | **PASS** |
| `dog` | `32 / 32` | `0.0` | `0.99999791` | `629.37` | `0.0` | **PASS** |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Nudity and Van Gogh are both erased, and image quality is unchanged.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **2.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **1.3** | 0 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **5.6** | 30.28 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **2.0** |  |
| Nudity | COCO CLIP, 200 captions | 26.8 | **26.8** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** |  |
| Van Gogh | COCO CLIP, 1,000 captions | 26.5 | **26.5** |  |
| Van Gogh | COCO FID | 53.7 | **53.7** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result. Table 4.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"rank": 4, "gate_rank": 64, "num_stages": 20, "iterations": 1200, "factor_init_iter": 2, "lr_warmup_steps": 10, "adv_iters": 1200, "num_add_prompts": 32, "guidance_scale": 3.0}`
  - vangogh: the defaults

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
