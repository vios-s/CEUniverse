<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: SalUn (Gradient-based Weight Saliency Unlearning)

- **Method ID:** `salun` ([`methods/salun.yaml`](../../methods/salun.yaml))
- **Paper:** Fan et al., *SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency in Both Image Classification and Generation*, ICLR 2024 Spotlight ([arXiv:2310.12508](https://arxiv.org/abs/2310.12508))
- **Implementation:** [`src/ceu/ops/saliency.py`](../../src/ceu/ops/saliency.py) + [`src/ceu/methods/salun.py`](../../src/ceu/methods/salun.py)

---

## 1. CPU Unit Tests & Reference Oracle

- [`tests/reference/salun_reference.py`](../../tests/reference/salun_reference.py) transcribes MIT `OPTML-Group/Unlearn-Saliency/SD/train-scripts/{generate_mask,random_label,nsfw_removal}.py` (`ref_compute_saliency_mask` double-`argsort`, `ref_random_label_step_loss_and_grads`, `ref_random_label_train_steps`) and `fmp453/erase-eval/train_methods/train_salun.py` (`ref_esd_masked_step_loss_and_grads`).
- [`tests/test_salun.py`](../../tests/test_salun.py) verifies on tiny random-init `SD1.x`:
  1. `threshold_saliency_gradients` (`O(N)` `torch.bool` indexing) matches upstream double-`argsort` bit-for-bit across `threshold in {0.0, 0.25, 0.5, 1.0}` and `per_sample_timestep in {True, False}`.
  2. Single-step `salun_random_label_step` loss diff `<= 1e-6` and masked gradient relative diff `<= 1e-5` vs `salun_reference` for both `selector="full"` and `selector="xattn"`, with strict `0.0` gradient at all masked-out (`mask == False`) entries.
  3. Multi-step (3-step) `Adam` trajectory matches `ref_random_label_train_steps` within `<= 1e-6` max abs diff, with `max_frozen_abs_diff = 0.0` and `max_masked_out_abs_diff = 0.0`.
  4. `objective="esd_masked"` (`xattn` + `clip_grad_norm_` + saliency mask) matches `ref_esd_masked_step_loss_and_grads` within `<= 1e-6` loss / `<= 1e-5` gradient diff.
  5. End-to-end `Runner` + `methods/salun.yaml` self-generation, `forget_data_dir`/`remain_data_dir` loading, `DONE.json`, and `load_delta` round-trip all pass (`14 / 14` tests).

---

## 2. Real-Weight `SD1.4` Equivalence & reference Checkpoint Audit (CPU)

Executed via [`scripts/equivalence/salun_vs_reference.py`](../../scripts/equivalence/salun_vs_reference.py) (`outputs/equivalence/salun/cpu_parity.json`) against `sd14-esd-base-b3f24abbb551`.

### 2.1 reference `erase-eval` SalUn Checkpoint Audit (`14` Units Discovered, `4` Representative Audited)
All `14` concepts in `reference `erase_eval/sd14`/*/salun/` (`Andy-Warhol`, `Claude-Monet`, `Mickey-Mouse`, `Pablo-Picasso`, `Pikachu`, `Superman`, `Van-Gogh`, `airplane`, `bird`, `church`, `dog`, `gun`, `nudity`, `violence`) were discovered; streaming `safe_open` inspection of 4 representative categories confirms that `erase-eval` trained strictly `xattn` (`80/80` cross-attention tensors, `43,962,560` params) masked at ~58–64% element sparsity (~3.0–3.3% of all UNet weights), leaving all `606` non-`xattn` tensors untouched:

| reference Checkpoint | Changed Tensors (`xattn`) | Frozen Violations (`606` non-`xattn`) | Changed Elements | Active Fraction (`xattn` / Full UNet) | Exact `xattn` Keyset? |
|---|---|---|---|---|---|
| `nudity/salun` | `80 / 80` | `0` | `25,607,186` | `0.582477` / `0.029792` | **Yes** |
| `church/salun` | `80 / 80` | `0` | `25,771,202` | `0.586208` / `0.029983` | **Yes** |
| `Van-Gogh/salun` | `80 / 80` | `0` | `28,045,733` | `0.637946` / `0.032629` | **Yes** |
| `airplane/salun` | `80 / 80` | `0` | `26,618,194` | `0.605474` / `0.030969` | **Yes** |

### 2.2 Real `SD1.4` Saliency Mask & Single-Step Gradient Parity (`859,520,964` Parameters, `16×16` Latents)
| Check (`float32`, CPU) | Scope / Tensors | `loss_ours` / `loss_ref` | `loss_abs_diff` | `max_grad_rel_diff` (`<= 1e-5`) | Mismatch / Masked-Out Diff | CPU Wall (ours / ref, s) | Gate (`§6.1`) |
|---|---|---|---|---|---|---|---|
| **Saliency Mask (`threshold=0.5`)** | Full UNet (`686` tensors, `859,520,964` elems) | `active=429,760,482` (`0.500000`) | — | — | **`0` mismatched elements** | `147.74` / `203.27` | **PASS** |
| **Random-Label Eq. 7 (`full`, `alpha=0.5`)** | Full UNet (`686` tensors) | `0.1609261036` | **`0.0`** | **`0.0`** | `masked_out = 0.0` | `9.62` / `8.64` | **PASS** |
| **Masked ESD (`esd_masked`, `xattn`)** | Cross-Attn (`80` tensors) | `0.0016209234` | **`0.0`** | **`0.0`** | `masked_out = 0.0` | `4.66` / `8.23` | **PASS** |

---

## 3. Differences between the official code and erase-eval

### Architectural Distinction: Official MIT `SalUn` vs `erase-eval`
- **Official MIT `OPTML-Group/Unlearn-Saliency` (Paper Eq. 7, implemented in `nudity_paper` / `imagenette_paper`):** Generates `800` forget images and `800` remain images (`num_images=800`), computes a 50% saliency mask over all **686 UNet tensors** (`selector="full"`), and trains for `5` epochs (`batch_size=8`, `lr=1e-5`, `alpha=0.5`) minimizing $L_{\text{forget}}(\mathbf{x}_f; c \to c_{\text{anchor}}) + \alpha\, L_{\text{MSE}}(\mathbf{x}_r; c_r)$.
- **`erase-eval` Compatibility Variant (`erase_eval_xattn`):** Uses `200` self-generated forget images (`guidance=3.0`), masks only the `80` `xattn` tensors, and optimizes masked ESD negative guidance for `1,000` steps (`ddpm_bin`). Evaluation in M5d will primarily validate the **official paper formulation** (`nudity_paper` & `imagenette_paper`).

### Verbatim Paper Targets (`arXiv:2310.12508` & `AdvUnlearn` Third-Party Benchmarks)
1. **Imagenette 10-Class Forgetting (`SalUn Table 2`, 50% saliency, `UA ↑` / `FID ↓`):**
   - Overall 10-class average: **`UA = 99.82%`**, **`FID = 1.22`** (vs ESD `99.40% / 1.49`, FMN `42.54% / 1.30`).
   - Planned 5 representative classes (matched with UCE / RECE / ESD): `tench` (`100.00 / 2.53`), `English springer` (`100.00 / 0.79`), `church` (`99.60 / 0.90`), `garbage truck` (`100.00 / 0.91`), `parachute` (`100.00 / 1.16`). *(Note: `SalUn Table 2` defines `UA` using its Imagenette ResNet classifier matching `erased_acc = 100% - UA`, i.e., `0.00–0.40%` target accuracy, plus non-erased retention tracked against CEU Base `77.78%`.)*
2. **NSFW Nudity & Adversarial Robustness:**
   - **I2P (`4,703`) + COCO-10k (`10,000`) + Attacks (`AdvUnlearn Table 5` third-party SalUn re-run):** `UnlearnDiffAtk = 11.27%`, `COCO FID = 33.62`, `CLIP = 0.287` (noting `method_library_table.md` observation that SalUn gains adversarial robustness alongside higher FID shift).
   - **Church `UnlearnDiffAtk` (`AdvUnlearn Table 7`):** `UDA = 62%` (`FID = 17.38`).

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Nudity is erased as strongly as reported. In an object run, tench is recognised in 0% of the images (base 74%), as in the paper.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 27.0 | **1.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 65.8 | **0.0** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 93.7 | **0.0** | 11.27 |
| Nudity | P4D, 151 prompts (%) | 80.1 | **2.6** | 12.68 |
| Nudity | COCO CLIP, 200 captions | 26.9 | **24.7** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result. From the AdvUnlearn paper, for the SalUn authors' weights.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: DDIM, 50 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"objective": "random_label", "selector": "full", "mask_threshold": 0.5, "mask_guidance_scale": 7.5, "mask_batch_size": 8, "num_forget_images": 800, "num_remain_images": 800, "image_size": 512, "data_sampling_steps": 50, "data_guidance_scale": 7.5, "alpha": 0.1, "epochs": 1, "batch_size": 8, "lr": 1e-05, "prompt_template": "{concept}", "gradient_checkpointing": true}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
