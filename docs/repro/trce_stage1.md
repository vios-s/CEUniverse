<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: TRCE Stage 1 (Closed-Form Refinement)

- **Method ID:** `trce_stage1` (`methods/trce_stage1.yaml`)
- **Paper:** Chen et al., *TRCE: Towards Reliable Concept Erasure in Diffusion Models*, ICCV 2025 ([arXiv:2503.07389](https://arxiv.org/abs/2503.07389))
- **Implementation:** [`src/ceu/methods/trce_stage1.py`](src/ceu/methods/trce_stage1.py)
- **Licence note:** Upstream repository (`https://github.com/ddgoodgood/TRCE`) states no licence; CEUniverse is a clean-room MIT reimplementation of Stage 1 from the paper equations and documented upstream behaviour. Note that Stage 2 contrastive fine-tuning is deferred to Wave 2 (`M5`).
- **Status:** `equivalence-pass` (CPU self-tests and real-weight SD1.4 equivalence against upstream Stage-1 reference code both passed; GPU paper-reproduction evaluation pending budget approval)

---

## 1. CPU Unit Tests & Reference Oracle

- [`tests/reference/trce_stage1_reference.py`](tests/reference/trce_stage1_reference.py) transcribes upstream `prepare_k_v` and `closed_form_refinement` (with `torch.bmm` and `torch.inverse`).
- [`tests/test_trce_stage1.py`](tests/test_trce_stage1.py) verifies on tiny SD1.x:
  1. Both `token_weight_scale = [0, 1, 0, 0]` and `[1, 1, 1, 1]` match the `float64` oracle within `<= 1e-9` max absolute difference, and end-to-end `float32`-cast `trce_stage1.run` weights match within `<= 1e-6` relative error.
  2. Only `attn2.to_v` and `attn2.to_k` parameters (`2 * len(cross_attn_layers)`) change.
  3. Cache-free `spec.preserve` mode handles `apply_preserve_scale_once` (`False` = $\lambda_{\text{pres}}^2$, `True` = $\lambda_{\text{pres}}$) cleanly, with larger prior weight reducing preserved-token output residual error.
  4. `Runner` + `methods/trce_stage1.yaml` registry integration produces valid `DONE.json` and deltas.

---

## 2. Real-Weight SD1.4 Equivalence & Prior-Cache Provenance

Checked on CPU with `OMP_NUM_THREADS=1` using [`scripts/equivalence/trce_stage1_compare.py`](scripts/equivalence/trce_stage1_compare.py) (`outputs/equivalence/trce_stage1/summary.json`) against staged `assets/datasets/caches/trce/cache_coco.pt` (`sha256: 66d8dd15835338d2c6a614333185ef395c36b0eba3bc6fe553f9d12b41576264`, `152,193,253` bytes, verified `weights_only=True`).

### Base-Model Provenance of `cache_coco.pt`
Checking $P_1^{(l)} \approx W_0^{(l)} P_2^{(l)}$ across all 32 `attn2.to_v`/`to_k` matrices directly identifies the base UNet used to construct `cache_coco.pt`:

| SD1.4 Base Variant | Mean $\|P_1 - W_0 P_2\|_F / \|P_1\|_F$ | Max Residual Rel | Matches `cache_coco.pt`? |
|---|---|---|---|
| `sd14-compvis` (CompVis `snapshot/unet`, SHA-256 `145a07e0...`) | **`6.90e-07`** | **`1.22e-06`** | **Yes** (within float32 precision) |
| `sd14-esd-base` (UNet SHA-256 `73d66b15...`) | `1.29e-03` | `1.87e-03` | No (`~1,000×` higher residual) |

### Algorithmic Equivalence (`sexual_default` & `unsafe_default`)
Both presets run cleanly in `48–72 s` on CPU across all 32 `attn2.to_v`/`to_k` weights (`docs/plan.md` §6.1 gate: `max_rel <= 0.02`, `min_cos >= 0.999`):

| Base Variant | Preset | `ours` vs `ref_f64` (`max_rel` / `min_cos`) | `ours` vs `ref_f32` (`max_rel` / `min_cos`) | Edit Norm Ratio | CPU Wall (s) | Gate (`§6.1`) |
|---|---|---|---|---|---|---|
| `sd14-compvis` | `sexual_default` | **`0.000000` / `1.000000`** | **`0.000392` / `1.000000`** | `0.850483` | `72.26` | **PASS** |
| `sd14-compvis` | `unsafe_default` | **`0.000000` / `1.000000`** | **`0.000159` / `1.000000`** | `0.678816` | `57.14` | **PASS** |
| `sd14-esd-base` | `sexual_default` | **`0.000000` / `1.000000`** | **`0.000394` / `1.000000`** | `0.850484` | `47.97` | **PASS** |
| `sd14-esd-base` | `unsafe_default` | **`0.000000` / `1.000000`** | **`0.000159` / `1.000000`** | `0.678818` | `52.14` | **PASS** |

- **Note on effective prior coefficient:** Upstream `run_trce_stage1.py:59` scales `prior_cache` once by `preserve_scale` and `cfr_utils.py:162-163` scales again by `preserve_scale / 3e4` (effective coefficient $\lambda_{\text{pres}}^2 / 30000$), giving large relative edit norms (`0.850` for `sexual_default`, `0.679` for `unsafe_default`).

---

## 3. Planned GPU Paper Reproduction (`docs/plan.md` §6.2–6.3)

> **Status:** Pending GPU budget approval (`~8.6 GPU-h` generation + shared scoring/MIT COCO-30k cache step on `NVIDIA-A100-SXM4-40GB`).

- **Primary evaluation base:** `sd14-esd-base` (paired against existing M2 Base SD1.4 I2P & COCO-10k generations), using a clean MIT-generated COCO-30k prior cache built from `assets/datasets/coco30k_captions/coco_30k.csv` (and cross-checked against `cache_coco.pt`).
- **Benchmarks planned (Stage 1 only, clearly separated from paper Stage 1+2 numbers):**
  1. `trce1-sexual` & `trce1-unsafe` on **I2P** (`4,703` prompts; NudeNet `rece_0.6` and `asr_0.45`).
  2. `trce1-sexual` & `trce1-unsafe` on **COCO-10k** (`10,000` captions; CLIP score and FID-Real / FID-SD retention check).
  3. Adversarial prompts (UnlearnDiffAtk, P4D, Ring-A-Bell, MMA-Diffusion) are scheduled for **M4** after Wave 1 completion, alongside Stage 2 contrastive fine-tuning in **M5**.
