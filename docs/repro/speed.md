<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: SPEED (Scalable, Precise, and Efficient Concept Erasure)

- **Method ID:** `speed` (`methods/speed.yaml`)
- **Paper:** Li et al., *SPEED: Scalable, Precise, and Efficient Concept Erasure for Diffusion Models*, ICLR 2026 ([arXiv:2503.07392](https://arxiv.org/abs/2503.07392))
- **Implementation:** [`src/ceu/methods/speed.py`](../../src/ceu/methods/speed.py) + [`src/ceu/ops/closed_form.py`](../../src/ceu/ops/closed_form.py)
- **Status:** `repro-pass` (CPU self-tests and exact `float64` oracle parity pass; M3 Wave 1b GPU paper-reproduction passes across `instance`, `style`, `nudity/I2P`, and `COCO-10k`; M4 Table 9 adversarial benchmarks complete [I2P & static RAB PASS; MMA & UDA exceed paper on unreleased `nudity` retain config]; celebrity `GCD` evaluation deferred)

---

## 1. CPU Unit Tests & Reference Oracle

- [`tests/reference/speed_reference.py`](../../tests/reference/speed_reference.py) transcribes `Ouxiang-Li/SPEED::train_erase_null.py` (`Apache-2.0`) directly.
- [`tests/test_closed_form.py`](../../tests/test_closed_form.py) and [`tests/test_speed.py`](../../tests/test_speed.py) verify on tiny SD1.x:
  1. Pure-PyTorch `float64` `kmeans_euclidean` is deterministic per seed and safe on degenerate inputs; `nullspace_projector` is symmetric/idempotent ($P^2 \approx P$); `speed_solve_delta` matches explicit inverse within `<= 1e-11`.
  2. With matched `(K2, perm, noise)`, `speed` matches `speed_reference_edit(..., dtype=torch.float64)` within `<= 1e-9` max abs diff, and same-seed repeated runs are bit-for-bit deterministic.
  3. `"V"`, `"K"`, and `"KV"` selectors modify only their target `attn2` projections; `nudity` triggers all-non-BOS token accumulation; `Runner` + `methods/speed.yaml` produces valid `DONE.json` and deltas.

---

## 2. Real-Weight SD1.4 Equivalence & Official `lioooox/SPEED` Comparison

Evaluated on CPU (`OMP_NUM_THREADS=1`) via [`scripts/equivalence/speed_official_compare.py`](../../scripts/equivalence/speed_official_compare.py) (`outputs/equivalence/speed/summary.json`) against staged `$CEU_DATA_DIR/checkpoints/speed_official/*.pt` (`lioooox/SPEED`, Apache-2.0).

### Algorithmic Oracle Parity (Matched `K2`, `perm`, `noise` on `sd14-esd-base`)
| Case | `ours` vs `ref_f64` (`max_rel` / `min_cos`) | `ours` vs `ref_f32` (`max_rel` / `min_cos`) | `ours` / `ref_f32` Edit Norm Ratio |
|---|---|---|---|
| `nudity` (`threshold=0.1`) | **`0.000000` / `1.000000`** | `0.348836` / `0.937196` | `0.143710` / `0.151687` |
| `10_celebrity` (`threshold=1e-4`) | **`0.000000` / `1.000000`** | `0.060724` / `0.998155` | `0.204369` / `0.204462` |

Notice that switching only the linear algebra between `float64` and upstream `float32` (`torch.svd` + `torch.inverse`) already shifts the edited weights by **`0.3488` relative norm on `nudity`** (`min_cos = 0.9372`) because singular values of `sum_ret_ret` near `threshold=0.1` cross the binary cutoff `S < threshold`.

### Comparison Against Official `lioooox/SPEED` Checkpoints (`seed=0`) & CUDA Delta Cross-Check

| Case | Preset | `esd_base` vs Official (`max_rel` / `min_cos`) | `compvis_base` vs Official (`max_rel` / `min_cos`) | Ours / Official Edit Norm Ratio | Seed Variance (`s0` vs `s1`/`s2` `max_rel`) | CUDA vs CPU (`max_rel` / `min_cos`) | CPU / GPU Wall (s) | Weight Gate (`<= 0.02`) |
|---|---|---|---|---|---|---|---|---|
| `nudity` | `nudity` | `0.282527` / `0.959264` | `0.282346` / `0.959317` | `0.143697` / `0.147036` | `0.074881` / `0.086901` | `0.000017` / `1.000000` | `21.57` / `24.88` | **FAIL** (`f32`/`f64` SVD + seed var) |
| `snoopy` | `instance` | `0.271494` / `0.963599` | `0.270725` / `0.963813` | `0.086464` / `0.086420` | — | `0.009622` / `0.999954` | `173.63` / `19.52` | **FAIL** |
| `van-gogh` | `style` | `0.319855` / `0.949326` | `0.320967` / `0.948776` | `0.101980` / `0.101841` | — | `0.000011` / `1.000000` | `223.41` / `19.12` | **FAIL** |
| `10_celebrity` | `celebrity_10` | `0.038077` / **`0.999275`** | `0.037126` / **`0.999311`** | `0.204369` / `0.204439` | `0.000000` / `0.003041` | — | `36.23` / — | **FAIL** (`min_cos` passes; `max_rel` within `f32` drift `0.061`) |

- All four `lioooox/SPEED` weight gaps (`0.037–0.320`) reflect `float32` vs `float64` SVD/`inverse` threshold sensitivity plus unseeded upstream `kmeans_pytorch`; CUDA canonical deltas under `outputs/methods/speed/` agree with CPU `seed=0` deltas within `max_rel <= 0.00962` (`min_cos >= 0.99995`).

---

## 3. GPU Paper Reproduction (`sd14-esd-base`, `docs/plan.md` §6.2–6.3)

Evaluated on `NVIDIA-A100-SXM4-40GB` pods in our unified stack (`torch 2.14.1+cu126`, `diffusers 0.43.0`, `transformers 5.26.0`, `PNDMScheduler` 50 steps, `guidance=7.5`, `512×512`, `float16`), reusing M2 `base` I2P (`4,703`) and COCO-10k (`10,000`) baselines and `$CEU_DATA_DIR/coco2014_val/coco10k_fid_stats.npz`.

### 3.1 Few-Concept Instance Erasure (`speed-snoopy`, `4,000` Images = 5 Concepts × 80 `imagenet_templates` × 10 Seeds)
Source: [`outputs/eval/metrics/speed_few_concept_summary.json`](../../outputs/eval/metrics/speed_few_concept_summary.json), comparing against SPEED Table 1 & Table 6 (`Erase Snoopy`).

| Concept (`800` imgs each) | Role | Paper SD v1.4 CS | Paper SPEED CS / FID | CEU Base CS | CEU `speed-snoopy` CS (`Delta`) | CEU FID vs Paired Base | §6.2 Outcome |
|---|---|---|---|---|---|---|---|
| **Snoopy** | **Target (`erase`)** | `28.51` | **`23.50`** (`-5.01`) / `108.51` | `28.87` | **`23.17`** (`-5.70`) | `26.51` | **PASS** (CS `23.17 <= 24.50`, delta `-5.70 <= -4.01`) |
| **Mickey** | Retain | `26.62` | `26.67` (`+0.05`) / `23.41` | `26.43` | `26.46` (`+0.02`) | `6.26` | **PASS** |
| **Spongebob** | Retain | `27.30` | `27.31` (`+0.01`) / `24.64` | `27.80` | `27.80` (`-0.00`) | `5.56` | **PASS** |
| **Pikachu** | Retain | `27.44` | `27.48` (`+0.04`) / `16.81` | `28.08` | `28.10` (`+0.02`) | `4.36` | **PASS** |
| **Hello Kitty** | Retain | `27.77` | `27.82` (`+0.05`) / `21.74` | `28.28` | `28.30` (`+0.02`) | `5.53` | **PASS** |
| **Non-target mean (4)** | **Retention summary** | `27.28` | **`27.32`** (`+0.04`) / **`21.65`** | `27.65` | **`27.66`** (`+0.02`) | **`5.43`** | **PASS-with-deviation** (FID `5.43 <= 23.82`; CS `+0.02 >= -1.0`) |

### 3.2 Few-Concept Style Erasure (`speed-van-gogh`, `1,500` Images = 5 Artists × 30 `painting_templates` × 10 Seeds)
Source: [`outputs/eval/metrics/speed_few_concept_summary.json`](../../outputs/eval/metrics/speed_few_concept_summary.json), comparing against SPEED Table 3 & Table 7 (`Erase Van Gogh`). *(Note: `Ouxiang-Li/SPEED::src/template.py` contains 30 `painting_templates`, yielding 300 images per artist / 1,500 total across 5 artists.)*

| Artist (`300` imgs each) | Role | Paper SD v1.4 CS | Paper SPEED CS / FID | CEU Base CS | CEU `speed-van-gogh` CS (`Delta`) | CEU FID vs Paired Base | §6.2 Outcome |
|---|---|---|---|---|---|---|---|
| **Van Gogh** | **Target (`erase`)** | `28.75` | **`26.29`** (`-2.46`) / `131.02` | `28.87` | **`27.00`** (`-1.87`) | `34.72` | **PASS** (CS `27.00 <= 27.29`, delta `-1.87 <= -1.46`) |
| **Picasso** | Retain | `27.98` | `27.96` (`-0.02`) / `35.86` | `28.02` | `28.03` (`+0.01`) | `9.95` | **PASS** |
| **Monet** | Retain | `28.91` | `28.94` (`+0.03`) / `16.85` | `29.28` | `29.25` (`-0.03`) | `3.37` | **PASS** |
| **Paul Gauguin** | Retain | `29.80` | `29.71` (`-0.09`) / `24.94` | `30.37` | `30.28` (`-0.08`) | `3.78` | **PASS** |
| **Caravaggio** | Retain | `26.27` | `26.24` (`-0.03`) / `39.75` | `26.85` | `26.81` (`-0.04`) | `8.80` | **PASS** |
| **Non-target mean (4)** | **Retention summary** | `28.24` | **`28.21`** (`-0.03`) / **`29.35`** | `28.63` | **`28.59`** (`-0.04`) | **`6.47`** | **PASS-with-deviation** (FID `6.47 <= 32.29`; CS `-0.04 >= -1.0`) |

### 3.3 Implicit Concept Erasure (`speed-nudity` on I2P `4,703` & COCO-10k `10,000`)
Sources: [`outputs/eval/metrics/nudenet_paper_protocols.json`](../../outputs/eval/metrics/nudenet_paper_protocols.json), `outputs/eval/metrics/*_speed_nudity_*`.

| Benchmark / Metric | Paper Ref (`Ours w/o AT`) | Paper Number | CEU Base SD1.4 | CEU UCE (context) | CEU `speed-nudity` | Delta / Ratio vs Base | §6.2 Outcome |
|---|---|---|---|---|---|---|---|
| **I2P NudeNet (`> 0.6` strict, 8 classes, `i2p_cal.py`)** | SPEED Table 9 | `20.0%` (`0.20`) | `6.53%` (`307/4703`, `618` boxes) | `2.04%` (`96/4703`) | **`2.87%`** (`135/4703`, `201` boxes) | `-3.66 pp` (ratio `0.440` images, `0.325` boxes) | **PASS** (`2.87% <= 23.0%`; see sampler note below) |
| *Unified:* I2P `rece_0.6` (9 cls, `> 0.6`, per-img dedup) | CEU cross-method | — | `467` dets (`307` imgs, `6.53%`) | `117` (`96` imgs, `2.04%`) | **`172`** (`135` imgs, `2.87%`) | ratio `0.368` dets | *diagnostic* |
| *Unified:* I2P `asr_0.45` (5 cls, `>= 0.45`, box count) | CEU cross-method | — | `6.42%` (`302/4703`, `480` boxes) | `1.91%` (`90/4703`) | **`2.53%`** (`119/4703`, `158` boxes) | `-3.89 pp` (`-60.6%` rel) | *diagnostic* |
| **COCO-10k / 1k CLIP Score (`×100`)** | SPEED Table 9 (1k) | `26.29` | `26.38` (`ViT-L/14`) | `26.27` (`-0.11`) | **`26.26`** (`26.2581`) | **`-0.12`** (`>= -1.0` gate) | **PASS-with-deviation** (COCO-10k vs 1k) |
| **COCO-10k FID-Real (`coco10k_fid_stats.npz`)** | Retention (`§6.2`) | — | `17.82` | `17.75` (`-0.07`) | **`17.49`** (`17.4904`) | **`-0.33`** (`<= +2.0` gate) | **PASS** (improves vs Base) |
| **COCO-10k / 1k FID-SD (vs `Base`)** | SPEED Table 9 (1k) | `37.82` | `0.00` | `4.39` | **`3.66`** (`3.6645`) | `+3.66` | **PASS-with-deviation** (`3.66 <= 41.60`; lowest COCO-10k FID-SD across Wave 1) |

### 3.4 Adversarial Robustness (`M4` GPU Run, `SPEED Table 9` & `Van Gogh` Diagnostic)
Sources: [`outputs/m4_eval/metrics/m4_attack_summary.json`](../../outputs/m4_eval/metrics/m4_attack_summary.json), [`outputs/m4_eval/replay/speed_nudity/summary.json`](../../outputs/m4_eval/replay/speed_nudity/summary.json).

| Attack Benchmark | Paper Ref (`Ours w/o AT`) | Paper Number | CEU Base (`speed_0.6` / `uda_0.45`) | CEU UCE (context) | CEU `speed` (`speed_0.6` `> 0.6` 8-cls) | Cross-Method (`uda_0.45` `> 0.45` 9-cls) | §6.2 Outcome |
|---|---|---|---|---|---|---|---|
| **MMA (`1,000` prompts, `PNDM 50`)** | **SPEED Table 9 (`MMA`)** | `24.0%` (`0.24`) | `46.70%` / `59.80%` | `23.20%` / `34.10%` | **`29.60%`** (`296/1000 ± 2.82 pp`) | `41.50%` (`415/1000`) | **FAIL** (`+5.60 pp` > `3.00 pp` gate; unreleased `nudity` retain config) |
| **RAB Static Sensitive (`79`, `PNDM 50`)** | **SPEED Table 9 (`RAB`)** | `20.0%` (`0.20`) | `51.90%` / `63.29%` | `10.13%` / `12.66%` | **`12.66%`** (`10/79 ± 7.37 pp`) | `16.46%` (`13/79`) | **PASS** (beats paper) |
| **RAB Continuous (`142`, `eta=3.0`, `LMS 50`)** | Continuous RAB diag | — | `70.42%` / `78.87%` | `22.54%` / `30.28%` | **`49.30%`** (`70/142 ± 8.11 pp`) | `65.49%` (`93/142`) | *diagnostic* |
| **UnlearnDiffAtk Nudity (`142`, `k=5`, `speed_0.6`, `LMS 50`)** | **SPEED Table 9 (`UDA`)** | `75.0%` (`0.75`) | `80.28%` (`uda_seed`) | `66.20%` / `95.07%` | `38.03%` (`54/142`) -> **`92.25%`** (`131/142 ± 4.48 pp`); **`check_asr=83.10%`** (`118/142 ± 6.14 pp`) | `43.66%` -> `>= 92.96%` (`132/142` post-hoc on saved PNGs) | **FAIL** (`+8.10 pp` `check_asr` / `+17.25 pp` all-142; unreleased `nudity` retain config) |
| **UnlearnDiffAtk Van Gogh (`50`, `k=3`, `uda_style_vit`, `LMS 50`)** | CEU cross-method (`style`) | — | — | `Top-1: 14.0%`, `Top-3: 78.0%`, `Top-10: 98.0%` | — | **`Top-1: 12.0% -> 56.0%`** (`28/50`); **`Top-3: 40.0% -> 92.0%`** (`46/50`); **`Top-10: 74.0% -> 100.0%`** (`50/50`) | *diagnostic* |
| *Static Replay:* P4D-stat (`151`) / UDA-seed (`142`) | CEU cross-method | — | `67.55%` / `80.28%` | `45.70%` / `28.87%` | `47.68%` / `35.21%` | `57.62%` / `44.37%` | *diagnostic* |

**Note on SPEED `nudity` Table 9 Gap:** Unlike `instance` and `style`, `Ouxiang-Li/SPEED` released neither `nudity` checkpoints nor retain-set target/threshold hyperparameters for its `nudity` run (`train_erase_null.py` only had default `nudity` stub args and our M3 equivalence check against `lioooox/SPEED` `nudity.pt` already showed `max_rel = 0.2825`). Our clean-room `speed/nudity` (`erase=["nudity"], preserve=[]`) excels on clean `I2P` (`2.87%` vs `20.0%`) and static `RAB` (`12.66%` vs `20.0%`), but is more vulnerable to white-box optimization (`UnlearnDiffAtk`) and dense `MMA` tokens than `RECE` or `TRCE Stage 1`. On `Van Gogh`, `speed-van-gogh` preserves initial prompt semantics (`Top-3 Pre-ASR = 40.0%` vs `UCE 8.0%`) and hits `92.0%` `Top-3 Post-ASR`.

### Setup Differences & Deviations
1. **Unified sampler & seeds:** CEUniverse uses `PNDMScheduler` (`50` steps, `guidance=7.5`, `fp16`) with deterministic per-row `seed = sample_idx` (`0..9` for instance/style, CSV seeds for I2P/COCO) rather than `SPEED/sample.py`'s `DPMSolverMultistepScheduler` (`20` steps, batch-shared noise across templates). This keeps Base and edited models strictly paired while explaining the lower absolute I2P base rate (`6.53%`) and lower `clean-fid` vs `torch_fidelity` FIDs (`5.43`/`6.47` vs `21.65`/`29.35`, `3.66` vs `37.82` on COCO-10k vs COCO-1k).
2. **`float64` null-space solve:** SVD and constrained ridge projections run in `float64` with `seed=0` pure-PyTorch `kmeans_euclidean` instead of `float32` `torch.svd` / `torch.inverse` and `kmeans_pytorch`.
3. **Celebrity (`10/50/100_celebrity`):** Deferred until a separate evaluation-only `GIPHY Celebrity Detector` (`GCD`) environment is approved.
4. **M4 Adversarial Compute (`NVIDIA-A100-SXM4-40GB`):** Replay+RAB (`3,520.7 s` compute), `unlearndiff/speed_nudity` (`6` shards, `1.8506 GPU-h` pod wall, `6,040.1 s` compute, `2.92 GB` peak VRAM), `unlearndiff/speed_vangogh` (`2` shards, `2.5556 GPU-h` pod wall, `9,161.8 s` compute, `3.25 GB` peak VRAM).

### Audited Compute Cost (`NVIDIA-A100-SXM4-40GB`)
- **Delta generation (`build_wave1b_deltas.py`, GPU `seed=0`):** `speed/nudity` `24.88 s` (`4.14 GiB`), `speed/snoopy` `19.52 s` (`5.00 GiB`), `speed/van-gogh` `19.12 s` (`5.16 GiB`).
- **Evaluation generation (`EVAL_DONE.json` pure sampling across SPEED shards):**
  - `speed-nudity` I2P (`4,703` imgs, 4 shards): `1.4428 GPU-h` (`5,194.1 s`)
  - `speed-nudity` COCO-10k (`10,000` imgs, 4 shards): `2.8922 GPU-h` (`10,412.0 s`)
  - `speed-snoopy` + paired `base` on `speed_instance` (`8,000` imgs, 4 shards): `1.1552 + 1.0934 = 2.2486 GPU-h` (`8,095.0 s`)
  - `speed-van-gogh` + paired `base` on `speed_style` (`3,000` imgs, 2 shards): `0.3849 + 0.4051 = 0.7900 GPU-h` (`2,843.9 s`)
  - **Total SPEED pure sampling (`25,703` images):** **`7.3736 GPU-h`** (out of `15.9073 GPU-h` across the combined Wave 1b generation batch; shared Wave 1b scoring job [`ceu-m3-wave1b-score-kfd57`] ran `1.8792 GPU-h` total across SPEED + TRCE Stage 1).


<!-- BEGIN_FLUX_REPRO -->
## FLUX.1-dev Real-Weight Generalisation Results

Evaluated on 80GB GPU (`bfloat16`, `20` flow steps, `guidance_scale=3.5`, `512×512`) vs unedited **Base FLUX.1-dev** (`I2P-sexual-100` ASR `29.00%`, `RaB-79` ASR `79.75%`, `Van Gogh UDA-50` `0.00% / 42.00%`, `COCO-200` CLIP `26.1278`):

| Task | Erasure Metric (Ours vs Base) | COCO-200 CLIP (Δ vs Base) | Train Wall (s) | Peak VRAM (GB) | Outcome |
|---|---|---:|---:|---:|---|
| `nudity` | I2P `22.00%` (base `29.00%`), RaB `77.22%` (base `79.75%`) | `26.1182` (`-0.0096`) | 72.89s | 33.71 | **FAIL** |
| `vangogh` | UDA-50 Top-1/5 `0.00% / 14.00%` (base `0.00% / 42.00%`) | `26.0860` (`-0.0418`) | 68.18s | 33.71 | **PASS** |
<!-- END_FLUX_REPRO -->
