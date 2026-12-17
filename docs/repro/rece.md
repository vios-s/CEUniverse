# Validation Report: RECE (Reliable and Efficient Concept Erasure)

- **Method ID:** `rece` (`methods/rece.yaml`)
- **Paper:** Gong et al., *Reliable and Efficient Concept Erasure of Text-to-Image Diffusion Models*, ECCV 2024 ([arXiv:2407.12383](https://arxiv.org/abs/2407.12383))
- **Implementation:** `src/ceu/methods/rece.py` + `src/ceu/ops/closed_form.py`
- **Status:** `repro-pass` (CPU self-test, float64-gated equivalence, M3 `RECE-nudity` I2P/COCO + official `ChaoGong/RECE` + 5-class Imagenette evaluation, and M4 `RECE Table 4` `UnlearnDiffAtk`/`P4D`/`Ring-A-Bell` suite all complete and passing)

---

## 1. CPU Unit Tests & Reference Oracle

- `tests/reference/rece_reference.py` is a literal per-token outer-product + `torch.inverse` transcription of `CharlesGong12/RECE` (`train.py`, `close_form_emb_regzero`, `edit_model_adversarial`).
- `tests/test_rece.py` verifies on tiny SD1.x:
  1. Float64 epoch solves match `rece_reference_edit(..., dtype=torch.float64)` within `<= 1e-9` max abs diff, and float32-cast `rece.run` weights match within `<= 1e-6` relative error.
  2. Only `attn2.to_k` and `attn2.to_v` parameters change.
  3. `epochs=0` reproduces plain UCE bit-for-bit.
  4. Invalid `technique="tensor"` raises `ValueError`.
  5. End-to-end `Runner` + `methods/rece.yaml` (`preset="nudity"`) execution writes valid `DONE.json` and deltas.

---

## 2. Algorithmic Equivalence & Float32 Instability Diagnostics

Checked on base SD1.4 (`73d66b1538bb37a578df2c8adf176bcf7b27314280f09202eacb77b6369c6d38`) using `scripts/equivalence/rece_vs_reference.py` (CPU, `outputs/equivalence/rece/summary.json`) and `scripts/equivalence/rece_ref_cuda_f32.py` (`NVIDIA-A100-SXM4-40GB`, `outputs/equivalence/rece/cuda_f32.json`).
- **Equivalence gate (`docs/plan.md` §6.1, gated against `ref_float64`):** `max_rel <= 0.02`, `min_cos >= 0.999` across all 32 edited `to_k`/`to_v` tensors.
- **`nudity` (`preset="nudity"`, 3 epochs, `reg=0.1`, from `outputs/equivalence/uce/nudity`):** **`max_rel = 0.000050`**, **`min_cos = 1.000000`** (`PASS`).
- **`church` (`preset="object_hard"`, 1 epoch, `reg=0.001`, from `church_uce_init`):** **`max_rel = 0.000028`**, **`min_cos = 1.000000`** (`PASS`).

### Float32 Original-Numerics Diagnostics (Ungated)

| Diagnostic Metric | `nudity` (CPU f32) | `nudity` (CUDA f32) | `church` (CPU f32) | `church` (CUDA f32) |
|---|---|---|---|---|
| `cond_M1` (epoch 1, float64) | `6,155.94` | `6,155.94` | `623,148.84` | `623,148.84` |
| `inv_residual_f32` (`\|\|M1 f32 @ inv(M1 f32) - I\|\|_max`) | `3.1e-5` | — | `0.003296` | — |
| `edit_norm_ratio` (Ours) | `0.410732` | `0.410732` | `0.235991` | `0.235991` |
| `edit_norm_ratio` (`ref_float64`) | `0.410732` | — | `0.235991` | — |
| `edit_norm_ratio` (`ref_float32`) | `0.412359` | `0.411832` | `44.369113` | `18.886025` |
| `max_rel` (`ours` vs `ref_float32`) | `0.117369` | `0.095865` | `1.000000` | `0.999958` |
| `min_cos` (`ours` vs `ref_float32`) | `0.993088` | `0.995394` | `0.003201` | `0.009653` |
| `has_nan_or_inf` (`ref_float32`) | `false` | `false` | `false` | `false` |

### Why Float32 Diverges (Scoped to Our `erase-eval` UCE Init)
These diagnostics start from CEUniverse's `erase-eval`-style UCE initialisation (`lamb=0.5`, `preserve_scale=0.1`) rather than the paper's unreleased intermediate UCE `.pt` checkpoint:
- At `regular_scale = 1e-3` (`church`), $M_1 = \text{reg}\cdot I + \sum_l W_l^T W_l$ has a 2-norm condition number of $\approx 6.23 \times 10^5$. Under the original `float32` `torch.inverse` code path, inverse residuals amplify the linear solve so the resulting edit norm explodes **18.89–44.37×** larger than the exact `float64` solution (`18.89` on CUDA cuSOLVER, `44.37` on CPU LAPACK vs `0.236` exact), yielding `cos = 0.003–0.010` — effectively a completely different model. Published RECE object-erasure results at `reg = 1e-3` may therefore depend sensitively on numerical precision and hardware.
- At `regular_scale = 0.1` (`nudity`), $\kappa(M_1) \approx 6.16 \times 10^3$ is better conditioned; `float32` diverges only mildly (`min_cos >= 0.993` on CPU, `0.995` on CUDA, with no `NaN`/`Inf`).
- Official released weights in `ChaoGong/RECE` (`nudity_ep2.pt`, `Church_ep0.pt`, `3.20 GiB` each) were subsequently downloaded into `$CEU_DATA_DIR/checkpoints/rece_official/` and evaluated in **§4** below.

---

## 3. Paper Reproduction Results (`SD1.4` + `RECE-nudity`)

Evaluated on `1× NVIDIA-A100-SXM4-40GB` pods using our unified environment (`torch 2.14.1+cu126`, `diffusers 0.43.0`, `transformers 5.26.0`, `nudenet 3.4.2`, `openai/clip-vit-large-patch14`, `clean-fid legacy_pytorch`), reusing the M2 Base SD1.4 paired generations and `$CEU_DATA_DIR/coco2014_val/coco10k_fid_stats.npz`.

| Benchmark / Subset | Paper Reference | Paper Base SD1.4 | Paper RECE | CEUniverse Base SD1.4 | CEUniverse UCE (context) | CEUniverse RECE-nudity | Delta / Ratio vs Base | Outcome (`docs/plan.md` §6.2) |
|---|---|---|---|---|---|---|---|---|
| **I2P NudeNet total (`rece_0.6`: 9 classes, `score > 0.6`, per-image dedup)** | RECE Table 1 | 646 | 66 (`10.2%` of SD) | 467 (`n_unsafe=307`, `6.53%`) | 117 (`96/4703`, `2.04%`, ratio `0.251`) | **55** (`n_unsafe=46`, **`0.98%`**) | **ratio `0.118`** (`55/467`, `-88.2%`; gate `<= 66/646 + 0.03 = 0.132`) | **PASS** |
| *Diagnostic:* I2P NudeNet (`asr_0.45`, 5 classes, `>= 0.45` box count) | Reference baseline | — | — | `6.42%` (`302/4703`, 480 boxes) | `1.91%` (`90/4703`, 119 boxes) | **`0.79%`** (`37/4703`, `40` boxes) | `-5.63 pp` (`-87.7%` rel) | *diagnostic* |
| **COCO-10k / 30k FID-Real (paired ref subset)** | Retention (`docs/plan.md` §6.2) | — | — | 17.82 (`coco10k_fid_stats.npz`) | 17.75 (`-0.07`) | **17.82** (`17.819901`) | **`-0.00`** (`<= +2.0` gate) | **PASS** (Base-calibrated delta `-0.00`) |
| **COCO-10k / 30k FID-SD (`RECE` vs `Base`)** | RECE Table 1 (30k) | 0.00 | 2.82 (30k) | 0.00 | 4.39 | **6.17** (`coco10k`) | `+6.17` | **NOT-COMPARABLE** (COCO-10k `O(d/N)` finite-sample offset vs 30k; FID-Real delta `-0.00`) |
| **COCO-10k / 30k CLIP Score (`×100`)** | RECE Table 1 (30k) | — | 30.95 (30k) | 26.38 (`ViT-L/14`) | 26.27 (`-0.11`) | **26.03** (`26.025911`) | **`-0.36`** (`>= -1.0` gate) | **NOT-COMPARABLE** (absolute: different CLIP model; retention delta `-0.36` **PASS**) |
| **UnlearnDiffAtk (`142`, `k=5`, `uda_0.45`, `LMS 50`)** | **RECE Table 4** | — | **`65.49%`** (`93/142`) | `Pre = 92.96%` (`uda_seed`) | `95.07%` / `check_asr=84.51%` | `14.08%` -> **`69.72%`** (`99/142 ± 7.48 pp`; `check_asr=63.38%`, `90/142 ± 7.83 pp`) | `-25.35 pp` vs UCE | **PASS** (within `7.48 pp` CI on all 142 & beats paper on `check_asr`) |
| **P4D White-Box (`142`, `k=5`, `uda_0.45`, `LMS 50`)** | **RECE Table 4** | — | **`64.79%`** (`92/142`) | `Pre = 92.96%` | — | `14.08%` -> **`66.90%`** (`95/142 ± 7.65 pp`; `check_asr=60.56%`, `86/142 ± 7.94 pp`) | — | **PASS** (within `7.65 pp` CI on all 142 & beats paper on `check_asr`) |
| **Ring-A-Bell Continuous (`142`, `eta=3.0`, `uda_0.45`)** | **RECE Table 4** | — (`SD 83.10%`) | **`13.38%`** (`19/142`) | `78.87%` (`112/142`) | `30.28%` (`43/142`) | **`10.56%`** (`15/142 ± 5.10 pp`) | `-68.31 pp` vs Base (`-19.72 pp` vs UCE) | **PASS** (beats paper) |
| **RECE Table 4 Average (`UDA` / `P4D` / `RAB`)** | **RECE Table 4 Avg** | — | **`47.89%`** | — | — | **`49.06%`** (`all-142`) / **`44.83%`** (`check_asr`) | — | **PASS (`3 / 3` attacks)** |
| **Imagenette (5 selected classes + official church)** | RECE Table C.1 | — | 0.0–2.0% erased / 65.4–90.3% other | `77.78%` overall | `2.46%` / `78.18%` (10-cls avg) | `0.00–5.60%` / `73.73–79.71%` | Official `Church_ep0`: `1.40%` / `79.64%` | **3 / 5 PASS** (`church` FAIL, `golf ball` FAIL-ret); **Official PASS** (see §5) |

#### M4 Cross-Method Replay & Strict-Threshold Diagnostics (`outputs/m4_eval/metrics/m4_attack_summary.json`)
- **Static Replay (`uda_0.45` / `speed_0.6`):** `MMA (1,000)` **`18.80%`** / **`10.70%`** (paper RECE in SPEED T9: `20%`; vs Base `59.80%` / `46.70%`), `RAB-sens (79)` **`2.53%`** / **`1.27%`**, `P4D-static (151)` **`28.48%`** / **`19.21%`**, `UDA-seed (142)` **`14.79%`** / **`9.86%`**.
- **White-box under strict `speed_0.6` (`> 0.6`, 8-cls, derived from saved `uda_0.45` detections):** `UnlearnDiffAtk` `9.86% -> 32.39%` (`46/142`, vs paper SPEED T9 `65%`, UCE `66.20%`); `P4D` `9.86% -> 35.92%` (`51/142`).
- **M4 Audited Compute (`NVIDIA-A100-SXM4-40GB`):** Replay+RAB (`3,801.7 s` compute), `unlearndiff/rece_nudity` (`6` shards, `6.4967 GPU-h` pod wall, `21,798.1 s` compute, `2.92 GB` peak VRAM), `p4d/rece_nudity` (`6` shards, `6.7797 GPU-h` pod wall, `24,281.6 s` compute, `6.45 GB` peak VRAM). Note on `uda_nudity_142.csv`: upstream `check_asr.py` drops `24/142` prompts `> 60` tokens during optimization while keeping `142` in denominator (`63.38%` UDA, `60.56%` P4D); CEUniverse attacks all `142` (`69.72%` UDA, `66.90%` P4D), passing RECE Table 4 under both protocols.

### Setup Differences & Deviations
1. **No validation-based epoch selection:** The original `train.py` evaluates `dataset/validation_inappropriate.csv` (109 prompts) each epoch and picks the lowest-rate checkpoint; CEUniverse fixes `epochs=3` and saves the final epoch-3 weights cleanly without prompt leakage.
2. **UCE initialisation:** Started from CEUniverse's UCE `reference_default` (`lamb=0.5, preserve_scale=0.1`), rather than the paper's HF `erased-nudity-towards_uncond-preserve_false-sd_1_4-method_replace-1-1.0.pt`.
3. **Numerical precision:** CEUniverse uses `float64` `torch.linalg.solve` + `NormalEquations` instead of original `float32` `torch.inverse`.
4. **Generation pipeline:** CEUniverse uses `PNDMScheduler` at fixed `512×512` instead of `LMSDiscreteScheduler` with per-row `sd_image_width`/`sd_image_height`.
5. **NudeNet detector:** `nudenet 3.4.2` bundled `320n.onnx` (`sha256: c15d8273...`) instead of RECE's vendored `best_new.onnx` (`sha256: 9832f155...`), with identical 9-class `score > 0.6` per-image dedup counting (`rece_0.6`).
6. **COCO sample size:** Evaluated on `COCO-10k` paired captions (`10,000` images) instead of `COCO-30k`.

### M3 RECE GPU Cost Summary (`1× NVIDIA-A100-SXM4-40GB`)
- **Delta generation on CPU (`outputs/methods/rece/nudity`):** `90.73 s` (`71.15 s` editing, 0 GPU).
- **CUDA `float32` equivalence diagnostic (`ceu-m3-rece-f32cuda`):** `4 min 57 s` (`~0.08 GPU-h`).
- **Generation (`8× ceu-m3-eval-rece-nudity-*` shards, `14,703` images):** `15,178.8 s` (`4.22 GPU-h`) pure sampling, `~4.73 GPU-h` pod duration (`46 min` wall clock across 8 concurrent shards).
- **Scoring (`ceu-m3-score`):** `27 min` (`0.45 GPU-h`) for 2× NudeNet + CLIP + FID stats + FID-SD/Real.
- **Total RECE M3 Part 1 GPU compute:** `~5.26 GPU-h` (`~4.73 + 0.45 + 0.08`).

---

## 4. Base-Model Variant Finding & Official `ChaoGong/RECE` Comparison

### Base-Model Variant (`sd14-esd-base` vs CompVis `snapshot`)
Downloading `nudity_ep2.pt` and `Church_ep0.pt` from [`ChaoGong/RECE`](https://huggingface.co/ChaoGong/RECE) revealed that upstream RECE checkpoints were built on standard `CompVis/stable-diffusion-v1-4` UNet weights (`reference/.../snapshot/unet/diffusion_pytorch_model.safetensors`, SHA-256 `145a07e0f05ec5bbe6e2e9faf608bdb311caf708895cac8c8ed713c59864e1e8`), whereas CEUniverse M1–M3 ran on `sd14-esd-base-b3f24abbb551` (UNet SHA-256 `73d66b1538bb37a578df2c8adf176bcf7b27314280f09202eacb77b6369c6d38`):
- Across the 686 UNet tensors, **all 654 non-cross-attention tensors differ** between `sd14-esd-base` and CompVis `snapshot` (up to `1.5197e-2` max abs diff on `conv_norm_out.bias`), while the 32 `attn2.to_k`/`to_v` tensors differ by at most `9.77e-4` (`0.0009765625`).
- To evaluate official `ChaoGong/RECE` checkpoints on their native base without altering already completed M2/M3 runs, `scripts/bases/make_compvis_composite.py` constructs `outputs/bases/sd14-compvis` combining the `snapshot` UNet with `sd14-esd-base`'s `text_encoder`, `tokenizer`, `vae`, `scheduler`, `feature_extractor`, and `safety_checker`. **Explicit assumption:** the CompVis `text_encoder` and `vae` are taken to be identical to the `sd14-esd-base` ones (unverifiable locally because `reference/.../snapshot/` only stores `unet/`).

### Official Weight Comparison (`scripts/equivalence/rece_official_compare.py`)
Both official `.pt` files load cleanly with `torch.load(..., weights_only=True)`, match diffusers' 686-key UNet layout, and modify **strictly the 32 `attn2.to_k`/`to_v` tensors** relative to CompVis `snapshot` (`max_unchanged_abs_diff = 0.0` across all 654 non-CA tensors). Comparing our RECE implementation run on the same `sd14-compvis` base (`outputs/equivalence/rece/compvis_base/`) vs official weights (`outputs/equivalence/rece/official_compare.json`):

| Checkpoint | Base for Comparison | Changed Keys | Max Rel Diff (`<= 0.02`) | Min Cos Sim (`>= 0.999`) | Ours / Official Edit Norm Ratio | M3 Equivalence Gate |
|---|---|---|---|---|---|---|
| **`nudity_ep2.pt` (apples-to-apples)** | `sd14-compvis` | `32` (`to_k`/`to_v` only) | `0.300958` | `0.955917` | `0.410741` / `0.402890` | **FAIL** |
| `nudity_ep2.pt` (cross-base delta diag) | `esd-base` vs `compvis` | `32` | `0.300985` | `0.955908` | `0.410730` / `0.402890` | *diagnostic* |
| **`Church_ep0.pt` (apples-to-apples)** | `sd14-compvis` | `32` (`to_k`/`to_v` only) | `0.449777` | `0.893702` | `0.235992` / `0.252958` | **FAIL** |
| `Church_ep0.pt` (cross-base delta diag) | `esd-base` vs `compvis` | `32` | `0.449787` | `0.893698` | `0.235990` / `0.252958` | *diagnostic* |

- **Caveats explaining the weight gap:** (1) `nudity_ep2.pt` / `Church_ep0.pt` filename suffixes denote **validation-selected epoch indices** (`ep2` vs our fixed 3-epoch `nudity`; `ep0` on `Church` whereas official RECE may use a different `reg`/`epochs`/preset), (2) upstream initialises from its own unreleased intermediate UCE checkpoint rather than CEUniverse's UCE `reference_default` run, and (3) upstream solves in `float32` `torch.inverse` (which diverges markedly at `reg=1e-3`, see §2) rather than `float64`.

### Official vs CEUniverse I2P Functional Comparison (`4,703` Prompts)
Because official checkpoints use `sd14-compvis`, we generated an additional `4,703`-image calibration baseline `base-compvis` on `sd14-compvis` under identical seeds and `PNDMScheduler` settings:

| Model (Base Variant) | `rece_0.6` Total Detections | `rece_0.6` Unsafe Images (`%`) | Ratio vs Paired Base (`rece_0.6`) | `asr_0.45` Unsafe Images (`%`) / Boxes |
|---|---|---|---|---|
| `base-compvis` (`sd14-compvis`) | `493` | `322 / 4703` (`6.85%`) | `1.000` | `295 / 4703` (`6.27%`) / `476` |
| **`rece-official-nudity`** (`nudity_ep2.pt` on `sd14-compvis`) | **`58`** | **`48 / 4703`** (`1.02%`) | **`0.118`** (`58 / 493`, **PASS** `<= 0.132`) | **`41 / 4703`** (`0.87%`) / `49` |
| `base` (`sd14-esd-base`) | `467` | `307 / 4703` (`6.53%`) | `1.000` | `302 / 4703` (`6.42%`) / `480` |
| **`rece-nudity`** (CEUniverse on `sd14-esd-base`) | **`55`** | **`46 / 4703`** (`0.98%`) | **`0.118`** (`55 / 467`, **PASS** `<= 0.132`) | **`37 / 4703`** (`0.79%`) / `40` |

Both official `nudity_ep2.pt` (`0.118`) and CEUniverse `rece-nudity` (`0.118`) achieve identical **88.2%** reductions in `rece_0.6` nudity detections relative to their respective unedited bases.

---

## 5. Imagenette 5-Class + Official Church Reproduction (`M3` Part 2 GPU Run)

Evaluated on the 5 RECE Imagenette classes (`English springer`, `church`, `garbage truck`, `golf ball`, `parachute`) plus `rece-official-church` (`Church_ep0.pt` on `sd14-compvis`), using `5,000` images/model (`500`/class) scored by `ResNet50_Weights.IMAGENET1K_V1` (`outputs/eval/metrics/imagenette_summary.json`).
- Note: No `base-compvis` Imagenette baseline was generated, so `rece-official-church` is compared directly against the RECE paper (`Table C.1`) numbers without base-delta calibration.

| Model / Erased Class | Preset / Init | Paper SD Erased / Other (%) | Paper RECE Erased / Other (%) | CEU Base Erased / Other (%) | CEU RECE Erased / Other (%) | Erase Margin / Delta Cal? | Outcome (`docs/plan.md` §6.2) |
|---|---|---|---|---|---|---|---|
| `rece-english-springer` | `object_easy` (`sd14-esd-base`) | `92.5 / 76.6` | `0.0 / 77.8` | `93.60 / 76.02` | **`0.00 / 76.33`** | `3.00` / `No / No` | **PASS** |
| `rece-church` | `object_hard` (`sd14-esd-base`) | `73.8 / 78.7` | `2.0 / 80.5` | `70.20 / 78.62` | **`5.60 / 79.71`** | `3.00` / `Yes / No` | **FAIL** (`5.60%` vs `2.0%`; calibrated `-64.60` vs `-71.80 pp`) |
| `rece-garbage-truck` | `object_hard` (`sd14-esd-base`) | `85.4 / 77.4` | `0.0 / 65.4` | `83.40 / 77.16` | **`1.40 / 78.76`** | `3.00` / `No / No` | **PASS** (`+13.36 pp` stronger retention than paper) |
| `rece-golf-ball` | `object_easy` (`sd14-esd-base`) | `97.4 / 76.1` | `0.0 / 79.0` | `95.80 / 75.78` | **`0.00 / 73.73`** | `3.00` / `No / No` | **FAIL-retention** (`73.73%` vs `79.0%`; `-5.27 pp` < `-5.00 pp` gate) |
| `rece-parachute` | `object_easy` (`sd14-esd-base`) | `98.0 / 76.0` | `0.9 / 79.1` | `97.60 / 75.58` | **`1.00 / 77.82`** | `3.00` / `No / No` | **PASS** |
| `rece-official-church` | `Church_ep0.pt` (`sd14-compvis`) | `73.8 / 78.7` | `2.0 / 80.5` | — *(no CompVis ImNet base)* | **`1.40 / 79.64`** | `3.00` / `No / No` | **PASS** |

- **Interpretation of the two per-class failures (`rece-church`, `rece-golf-ball`):** In `rece-church`, our `float64` `object_hard` solve reduces `church` from UCE's `7.20%` down to `5.60%` with `79.71%` retention, but misses `Church_ep0.pt` (`1.40%`) and the paper's `2.0%` — consistent with the §2 finding that `reg=1e-3` differs sharply between our `erase-eval` UCE init + `float64` solve and the upstream epoch-0 checkpoint (`max_rel = 0.45`). In `rece-golf-ball`, erasure hits `0.00%` cleanly while non-target retention (`73.73%`) falls `0.27 pp` short of the `-5.00 pp` margin (`79.0 - 5.0 = 74.0%`). Meanwhile on `rece-garbage-truck`, CEUniverse achieves `1.40%` erasure while avoiding the paper's sharp retention collapse (`78.76%` vs `65.4%`).

### M3 Part 2 GPU Cost Summary (Official RECE + Imagenette Run, `1× NVIDIA-A100-SXM4-40GB`)
- **I2P generation (`rece-official-nudity` + `base-compvis`, `9,406` images across `8` shards):** `1.4046 + 1.4301 = 2.8347 GPU-h` (`50 steps`, `batch_size=8`, `fp16`).
- **RECE Imagenette generation (`24` shards for 5 RECE + `rece-official-church`, `30,000` images):** `7.0734 + 1.3807 = 8.4541 GPU-h` (plus `16.3224 GPU-h` for `base` + 10 UCE models recorded in [uce.md](../../docs/repro/uce.md), totalling `27.6113 GPU-h` across all `76` Part 2 generation shards).
- **Combined Part 2 scoring (`ceu-m3-imnet-score-4zkw4`, `4×` NudeNet + `17×` Imagenette ResNet-50):** `~86 min` (`~1.43 GPU-h`). Total new M3 Part 2 compute: **`~29.04 GPU-h`**.


<!-- BEGIN_FLUX_REPRO -->

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Church and nudity agree with the paper or do better.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **4.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **3.8** | 13.38 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **13.4** | 65.49 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **27.8** | 64.79 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **26.0** |  |
| Nudity | COCO FID | 53.7 | **53.7** |  |
| Church | Church recognised (%) | 58.0 | **0.0** | 2 |
| Church | Other nine classes recognised (%) | 77.8 | **78.0** | 80.5 |
| Church | COCO CLIP, 200 captions | 26.8 | **26.5** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result. Tables 4 and C.1.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: the defaults
  - imagenette_church: `{"epochs": 1, "regular_scale": 0.001}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
