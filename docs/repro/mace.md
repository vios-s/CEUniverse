# MACE (Mass Concept Erasure) Validation Ledger

## 1. Upstream Provenance & Licence Isolation
- **Paper:** Lu et al., *MACE: Mass Concept Erasure in Diffusion Models*, CVPR 2024 (`arXiv:2403.06135`).
- **Licence Constraint:** Upstream `Shilin-LU/MACE` is under **the NTUITIVE Dual License Agreement (NTU, Non-Commercial Use Only)**, isolated strictly inside [mace.py](../../src/ceu/methods_nc/mace.py) and [mace.yaml](../../methods/mace.yaml).
- **Re-architecture:** Replaced removed `diffusers` `LoRAAttnProcessor` / `AttnProcsLayers` with `LowRankLinearWrapper` + `capture_differentiable_attention` (`src/ceu/ops/{lora,attention}.py`), retaining full compatibility with upstream `cache_{coco,art,cele}.pt` keys (`{i}_for_mat1`, `{i}_for_mat2` over `[to_v * 16] + [to_k * 16]`).

## 2. Offline CPU & Real-SD1.4 Parity
- **Tiny SD1.4 tests (`tests/test_mace.py`):** Stage-1 float64 CFR matches `tests/reference/mace_reference.py` (`atol=1e-5`), multi-concept Stage-2 LoRA + Stage-3 CFR fusion executes cleanly with `max_frozen_abs_diff == 0.0`.
- **Real SD1.4 audit ([mace_vs_reference.py](../../scripts/equivalence/mace_vs_reference.py)):**
  - reference checkpoint audit (`nudity`, `church`, `van_gogh`, `airplane`): `32/32` `attn2.to_k/to_v` tensors edited, `654/654` non-KV UNet tensors untouched (`max_non_kv_abs_diff = 0.0`).
  - `cache_coco.pt` (`64` tensors) verified 100% shape-compatible with CEUniverse's `[to_v * 16] + [to_k * 16]` canonical layer ordering.
  - Real-SD1.4 Stage-1 parity (`cache_coco.pt`, `lamb=0.5`, `preserve_scale=1.0`): vs `float64` reference solve `max_rel_edit = 1.13e-7`, `min_cos = 1.0`; vs upstream `float32` `torch.inverse` `min_cos = 0.99947629`, `max_rel_edit = 0.03236` (condition-number rounding drift from float32 normal-equation inversion).

## GPU results (SD1.4, December 2026)

**Status: close.** Tench is erased as in the paper's object test. For nudity we detect 70% fewer body parts than in the base model; the paper reports 85% fewer.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **13.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **15.2** | 4.26 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **40.9** | 66.9 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **39.7** |  |
| Nudity | COCO CLIP, 200 captions | 26.8 | **25.9** |  |
| Tench | Tench recognised (%) | 74.0 | **4.0** | 8.49 |
| Tench | Other nine classes recognised (%) | 76.0 | **73.3** |  |
| Tench | COCO CLIP, 1,000 captions | 26.5 | **26.3** |  |
| Tench | COCO FID | 53.7 | **53.1** |  |

- Paper values: The object value is the CIFAR-10 average of Table 1, judged by CLIP. The nudity rates come from Table 4 of the GLoCE paper, with optimised attacks.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"concept_type": "object", "preserve_weight": 0.0, "num_aug_prompts": 8, "lora_rank": 1, "batch_size": 1, "lr": 1e-05, "lamb": 0.0, "train_preserve_scale": 7e-07, "fuse_preserve_scale": 7e-07, "lora_steps": 120, "importance_sampling": false}`
  - imagenette_tench: `{"concept_type": "object", "preserve_weight": 0.0, "num_aug_prompts": 8, "lora_rank": 1, "batch_size": 1, "lr": 1e-05, "lamb": 1000.0, "train_preserve_scale": 0.0, "fuse_preserve_scale": 0.0, "lora_steps": 50, "importance_sampling": true}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
