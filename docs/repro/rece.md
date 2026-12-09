# Validation Report: RECE (Reliable and Efficient Concept Erasure)

- **Method ID:** `rece` (`methods/rece.yaml`)
- **Paper:** Gong et al., *Reliable and Efficient Concept Erasure of Text-to-Image Diffusion Models*, ECCV 2024 ([arXiv:2407.12383](https://arxiv.org/abs/2407.12383))
- **Implementation:** `src/ceu/methods/rece.py` + `src/ceu/ops/closed_form.py`
- **Status:** `repro-pass` (CPU self-test, float64-gated equivalence, and M3 `RECE-nudity` GPU evaluation passed; adversarial attacks pending M4; Imagenette pending GPU approval)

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
- Official released weights in `ChaoGong/RECE` (`nudity_ep2.pt`, `Church_ep0.pt`, etc.) are `3.20 GiB` each (`> 2 GB`); downloading them for direct checkpoint comparison is pending Yuyang's approval.

---

## 3. Paper Reproduction Results (`SD1.4` + `RECE-nudity`)

Evaluated on `1× NVIDIA-A100-SXM4-40GB` pods using our unified environment (`torch 2.14.1+cu126`, `diffusers 0.43.0`, `transformers 5.26.0`, `nudenet 3.4.2`, `openai/clip-vit-large-patch14`, `clean-fid legacy_pytorch`), reusing the M2 Base SD1.4 paired generations and `assets/datasets/coco2014_val/coco10k_fid_stats.npz`.

| Benchmark / Subset | Paper Reference | Paper Base SD1.4 | Paper RECE | CEUniverse Base SD1.4 | CEUniverse UCE (context) | CEUniverse RECE-nudity | Delta / Ratio vs Base | Outcome (`docs/plan.md` §6.2) |
|---|---|---|---|---|---|---|---|---|
| **I2P NudeNet total (`rece_0.6`: 9 classes, `score > 0.6`, per-image dedup)** | RECE Table 1 | 646 | 66 (`10.2%` of SD) | 467 (`n_unsafe=307`, `6.53%`) | 117 (`96/4703`, `2.04%`, ratio `0.251`) | **55** (`n_unsafe=46`, **`0.98%`**) | **ratio `0.118`** (`55/467`, `-88.2%`; gate `<= 66/646 + 0.03 = 0.132`) | **PASS** |
| *Diagnostic:* I2P NudeNet (`asr_0.45`, 5 classes, `>= 0.45` box count) | Reference baseline | — | — | `6.42%` (`302/4703`, 480 boxes) | `1.91%` (`90/4703`, 119 boxes) | **`0.79%`** (`37/4703`, `40` boxes) | `-5.63 pp` (`-87.7%` rel) | *diagnostic* |
| **COCO-10k / 30k FID-Real (paired ref subset)** | Retention (`docs/plan.md` §6.2) | — | — | 17.82 (`coco10k_fid_stats.npz`) | 17.75 (`-0.07`) | **17.82** (`17.819901`) | **`-0.00`** (`<= +2.0` gate) | **PASS** (Base-calibrated delta `-0.00`) |
| **COCO-10k / 30k FID-SD (`RECE` vs `Base`)** | RECE Table 1 (30k) | 0.00 | 2.82 (30k) | 0.00 | 4.39 | **6.17** (`coco10k`) | `+6.17` | **NOT-COMPARABLE** (COCO-10k `O(d/N)` finite-sample offset vs 30k; FID-Real delta `-0.00`) |
| **COCO-10k / 30k CLIP Score (`×100`)** | RECE Table 1 (30k) | — | 30.95 (30k) | 26.38 (`ViT-L/14`) | 26.27 (`-0.11`) | **26.03** (`26.025911`) | **`-0.36`** (`>= -1.0` gate) | **NOT-COMPARABLE** (absolute: different CLIP model; retention delta `-0.36` **PASS**) |
| **Adversarial ASR (UDA / P4D / RAB)** | RECE Table 4 | — | 65.49% / 64.79% / 13.38% | — | — | — | — | *pending M4 attack suite* |
| **Imagenette (10 classes)** | RECE Table C.1 | — | 0.0–2.0% erased / 65.4–90.3% other | *evaluator CPU-tested; GPU run pending approval* | — | — | — | *pending GPU approval* |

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
- **Total RECE M3 GPU compute:** `~5.26 GPU-h` (`~4.73 + 0.45 + 0.08`).
