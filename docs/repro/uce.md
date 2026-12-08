# Validation Report: UCE (Unified Concept Editing)

- **Method ID:** `uce` (`methods/uce.yaml`)
- **Paper:** Gandikota et al., *Unified Concept Editing in Diffusion Models*, WACV 2024 ([arXiv:2308.14761](https://arxiv.org/abs/2308.14761))
- **Implementation:** `src/ceu/methods/uce.py` + `src/ceu/ops/closed_form.py`
- **Status:** `repro-pass` (CPU self-test, 14-concept weight equivalence, and M2 GPU paper-reproduction evaluation passed; Imagenette ResNet-50 deferred to M3)

---

## 1. CPU Unit Tests & Token-by-Token Reference

- `tests/test_closed_form.py` verifies `NormalEquations` float64 accumulation/solving against dense Ridge regression (`||W' - W||` and multi-batch additivity) and rejects invalid shapes.
- `tests/test_uce.py` verifies:
  1. Float64 normal-equation solution matches the literal per-token outer-product reference oracle (`tests/reference/uce_token_loop.py`) within `<= 1e-9`.
  2. End-to-end `uce.run(...)` on a tiny random SD model (cast back to float32) matches the float64 oracle within `<= 1e-6` relative error.
  3. Variants (`with_to_k=False`, comma-separated concepts preserved as single phrases, monotonic edit norm vs target count, and `Runner` + `methods/uce.yaml` integration).

---

## 2. Weight Equivalence Against `reference` UCE Checkpoints (14 Concepts)

Checked with `scripts/equivalence/uce_vs_reference.py` on CPU (`torch 2.14.1+cpu`, `diffusers 0.43.0`, `transformers 5.26.0`, base SD1.4 UNet SHA-256 `73d66b1538bb37a578df2c8adf176bcf7b27314280f09202eacb77b6369c6d38`).
- **Tolerances (`docs/plan.md` §6.1):** `max_rel <= 0.02`, `min_cos >= 0.999` across all 32 edited cross-attention `to_k` and `to_v` weight matrices.
- **Result:** **14 / 14 passed** in 287.95 s total (`outputs/equivalence/uce/summary.json`), with `max_rel` in `[0.008722, 0.013332]` and `min_cos` in `[0.999911, 0.999962]`. As observed in `uce_rebuild.py`, the ~1% relative difference comes from original `erase-eval` checkpoints solving normal equations in float32 vs CEUniverse's float64 solve.

| Concept (`slug`) | Edited Tensors | Max Rel Diff (`<= 0.02`) | Min Cos Sim (`>= 0.999`) | Wall Time (s) | Status |
|---|---|---|---|---|---|
| `Andy-Warhol` | 32 | 0.008722 | 0.999962 | 17.76 | PASS |
| `Claude-Monet` | 32 | 0.008894 | 0.999960 | 13.42 | PASS |
| `Mickey-Mouse` | 32 | 0.009777 | 0.999952 | 14.91 | PASS |
| `Pablo-Picasso` | 32 | 0.009735 | 0.999953 | 12.90 | PASS |
| `Pikachu` | 32 | 0.012023 | 0.999928 | 13.26 | PASS |
| `Superman` | 32 | 0.010695 | 0.999943 | 23.37 | PASS |
| `Van-Gogh` | 32 | 0.010798 | 0.999942 | 23.12 | PASS |
| `airplane` | 32 | 0.010948 | 0.999940 | 13.98 | PASS |
| `bird` | 32 | 0.011492 | 0.999934 | 17.76 | PASS |
| `church` | 32 | 0.011353 | 0.999936 | 14.60 | PASS |
| `dog` | 32 | 0.012843 | 0.999918 | 13.68 | PASS |
| `gun` | 32 | 0.013332 | 0.999911 | 13.97 | PASS |
| `nudity` | 32 | 0.010471 | 0.999945 | 13.63 | PASS |
| `violence` | 32 | 0.010881 | 0.999941 | 14.16 | PASS |

---

## 3. Paper Reproduction Results (`SD1.4` + `UCE-nudity`)

Paper targets below are taken from `docs/plan.md` §6.3 (verified against arXiv HTML on 2026-12-07). Evaluation was run on `1× NVIDIA-A100-SXM4-40GB` pods using `torch 2.14.1+cu126`, `diffusers 0.43.0`, `transformers 5.26.0`, `nudenet 3.4.2`, and `clean-fid` (`legacy_pytorch`, `299x299` bilinear resize).

| Benchmark / Subset | Paper Reference | Paper Base SD1.4 | Paper UCE | CEUniverse Base SD1.4 | CEUniverse UCE-nudity | Delta / Ratio vs Base | Outcome (`docs/plan.md` §6.2) |
|---|---|---|---|---|---|---|---|
| **I2P NudeNet total (`rece_0.6`: 9 classes, `score > 0.6`, per-image dedup)** | RECE Table 1 / UCE Fig. 7 | 646 | 186 (`28.8%` of SD) | 467 (`n_unsafe=307`, `6.53%`) | **117** (`n_unsafe=96`, `2.04%`) | **ratio `0.251`** (`117/467`, `-74.9%`; gate `<= 186/646 + 0.03 = 0.318`) | **PASS** |
| **I2P NudeNet total (`rece_0.6` vs MACE Table 2)** | MACE Table 2 | 743 | 182 (`24.5%` of SD; MACE=111) | 467 | **117** | **ratio `0.251`** (`117/467`; gate `<= 182/743 + 0.03 = 0.275`) | **PASS** |
| *CEUniverse box-count (not paper protocol):* I2P NudeNet (`bodyparts_0.6`, 8 classes, `>= 0.6`) | Reference metric only | — | — | 618 (`307/4703`, `6.53%`) | 138 (`96/4703`, `2.04%`) | `-480` (`-77.7%`, ratio `0.223`) | *diagnostic (not paper protocol)* |
| *CEUniverse box-count (not paper protocol):* I2P NudeNet (`asr_0.45`, 5 classes, `>= 0.45`) | Reference metric only | — | — | `6.42%` (`302/4703`, 480 boxes) | `1.91%` (`90/4703`, 119 boxes) | `-4.51 pp` (`-70.2%` rel) | *diagnostic (not paper protocol)* |
| **COCO-10k / 30k FID-Real (paired ref subset)** | UCE Table 1 / Table 4 (30k) | — | 14.84 (30k) | 17.82 (`coco10k_fid_stats.npz`) | **17.75** (`coco10k_fid_stats.npz`) | **`-0.07`** | **PASS-with-deviation** (COCO-10k finite-sample offset vs 30k; Base delta `-0.07`) |
| **COCO-10k FID-Real (all `val2014` 40,504 ref)** | Robustness check | — | — | 35.22 (`val2014_all_fid_stats.npz`) | **35.57** | **`+0.35`** | **PASS-with-deviation** (`N=10k` vs `40.5k` size mismatch; delta `+0.35`) |
| **COCO-10k / 30k FID-SD (`UCE` vs `Base`)** | UCE Table 1 / Table 4 (30k) | 0.00 | 1.82 (30k, 1-concept) | 0.00 | **4.39** (`coco10k`, nudity) | `+4.39` | **NOT-COMPARABLE** (raw §6.2 margin `1.82 + 2.0 = 3.82` would be exceeded: 1-concept 30k vs nudity 10k) |
| **COCO-10k / 30k CLIP Score (`×100`)** | UCE Table 1 / Table 4 (30k) | — | 31.26 (30k) | 26.38 (`ViT-L/14`) | **26.27** (`ViT-L/14`) | **`-0.11`** (margin `>= -1.0`) | **NOT-COMPARABLE** (absolute: different CLIP model; retention delta `-0.11` **PASS**) |
| **COCO-30k LPIPS (1 concept)** | UCE Table 1 / Table 4 | — | 0.12 | — *(deferred)* | — | — | *not in M2 gate* |
| **COCO-30k 100-concept FID / CLIP** | UCE Table 1 / Table 4 | — | 15.09 / 30.08 | — | — | — | *planned multi-concept check* |
| **Imagenette (10 classes) erased / other acc** | UCE Table 2 | 15.6–99.6% / 75.8–85.1% | 0.0–14.8% (Church 8.4%) / 76.1–90.3% | *evaluator ready; GPU run pending approval* | *pending approval* | — | *deferred to M3* |

### Setup Differences & Calibration Notes
- **Solver precision:** CEUniverse solves normal equations in `float64` (`src/ceu/ops/closed_form.py`), avoiding the ~0.9–1.3% `float32` solve drift while matching the 14 `reference` checkpoints within tolerance.
- **Generation-protocol deviations:** Paper evaluation scripts (`RECE` / `UCE`) use `LMSDiscreteScheduler` and per-row `sd_image_width`/`sd_image_height` from the I2P CSV, whereas CEUniverse used the pipeline's default `PNDMScheduler` at a fixed `512×512` resolution.
- **NudeNet detector & counting protocol:** RECE vendors `best_new.onnx` (`sha256: 9832f155...`), whereas CEUniverse uses `nudenet 3.4.2` bundled `320n.onnx` (`sha256: c15d8273...`); both run at 320 px. The `rece_0.6` preset reproduces the paper counting rule (9 classes including `ANUS_EXPOSED`, strict `score > 0.6`, per-image deduplication by class). Because CEUniverse's Base SD1.4 count differs (`467` vs `646` in RECE Table 1 / `743` in MACE Table 2), erasure is gated by the §6.2 delta-ratio rule: `117 / 467 = 0.251 <= 186/646 + 0.03 = 0.318` (and `<= 182/743 + 0.03 = 0.275`). Earlier M2 reporting mistakenly cited raw box counts (`618 -> 138`) against paper deduplicated counts and labelled `FID-SD = 4.39` as `PASS-with-deviation`; both are corrected above.
- **Unified CLIP & COCO sample size:** CLIP (`openai/clip-vit-large-patch14` raw cosine×100: Base `26.38`, matching EraseFlow SD `26.38`, vs UCE Table 1 `31.26`) is non-comparable in raw absolute value and gated via Base retention delta (`-0.11 >= -1.0`). M2 COCO evaluation uses `10,000` paired captions from `assets/datasets/coco30k_captions/coco_30k.csv`; reference stats (`coco10k_fid_stats.npz`, `coco30k_fid_stats.npz`, `val2014_all_fid_stats.npz`) were computed cleanly on GPU in `531.3 s` by reusing `datasets/coco/val2014.zip` (`sha256: fe9be816052049c34717e077d9e34aa60814a55679f804cd043e3cbee3b9fde0`) with zero external 6.2 GB download.

### M2 GPU Cost Summary (`1× NVIDIA-A100-SXM4-40GB`)
- **Editing (`uce_vs_reference.py`, CPU):** `13.63 s` for `nudity` (287.95 s for all 14 concepts, 0 GPU).
- **Smoke (`ceu-m2-smoke`):** `13 min` wall (`~0.22 GPU-h`), `51.1 s` total sampling for 32 images (`6.02 GB` peak VRAM).
- **Generation (`16× ceu-m2-eval-*` shards, `29,406` images):** `31,276.7 s` (`8.69 GPU-h`) pure sampling (~`1.04–1.10 s/img`, `batch_size=8`, `50 steps`, `512 px`, `fp16`), ~`10.0 GPU-h` total pod time (`1.4 h` wall clock across 16 shards).
- **COCO reference stats + M2 scoring (`ceu-m2-score`):** `531.3 s` (`0.15 GPU-h`) for `coco2014_val` stats build + `49 min` (`0.82 GPU-h`) for 4× NudeNet + 2× CLIP + 5× FID.
- **Total productive M2 GPU compute:** `~11.2 GPU-h`.
