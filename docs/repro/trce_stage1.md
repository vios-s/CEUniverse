<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: TRCE Stage 1 (Closed-Form Refinement)

- **Method ID:** `trce_stage1` (`methods/trce_stage1.yaml`)
- **Paper:** Chen et al., *TRCE: Towards Reliable Malicious Concept Erasure in Text-to-Image Diffusion Models*, ICCV 2025 ([arXiv:2503.07389](https://arxiv.org/abs/2503.07389))
- **Implementation:** [`src/ceu/methods_nc/trce_stage1.py`](../../src/ceu/methods_nc/trce_stage1.py) + [`scripts/caches/build_trce_coco_cache.py`](../../scripts/caches/build_trce_coco_cache.py)
- **Licence note:** Upstream repository (`https://github.com/ddgoodgood/TRCE`) states no licence; the CEUniverse solver is a clean-room reimplementation of Stage 1 from the paper equations and documented upstream behaviour. Its prompt templates match MACE's, which are non-commercial, so the method lives in `methods_nc/` and is for non-commercial research only. Note that Stage 2 contrastive fine-tuning is deferred to Wave 2 (`M5`).
- **Status:** `repro-pass` (CPU self-tests, real-weight SD1.4 equivalence, clean MIT COCO-30k prior cache cross-check, M3 `TRCE(T)` I2P/COCO eval, and M4 `TRCE Table 1` all-4 static adversarial CSV benchmarks `MMA`/`Ring-A-Bell`/`P4D`/`UnlearnDiff` all PASS)

---

## 1. CPU Unit Tests & Reference Oracle

- [`tests/reference/trce_stage1_reference.py`](../../tests/reference/trce_stage1_reference.py) is an independent check derived from the update equations: it solves the same weighted least-squares problem as one stacked system by QR, instead of through normal equations. It contains no upstream code.
- [`tests/test_trce_stage1.py`](../../tests/test_trce_stage1.py) verifies on tiny SD1.x:
  1. Both `token_weight_scale = [0, 1, 0, 0]` and `[1, 1, 1, 1]` match the `float64` oracle within `<= 1e-9` max absolute difference, and end-to-end `float32`-cast `trce_stage1.run` weights match within `<= 1e-6` relative error.
  2. Only `attn2.to_v` and `attn2.to_k` parameters (`2 * len(cross_attn_layers)`) change.
  3. Cache-free `spec.preserve` mode handles `apply_preserve_scale_once` (`False` = $\lambda_{\text{pres}}^2$, `True` = $\lambda_{\text{pres}}$) cleanly, with larger prior weight reducing preserved-token output residual error.
  4. `Runner` + `methods/trce_stage1.yaml` registry integration produces valid `DONE.json` and deltas.

---

## 2. Real-Weight SD1.4 Equivalence & Prior-Cache Provenance

Checked on CPU with `OMP_NUM_THREADS=1` using [`scripts/equivalence/trce_stage1_compare.py`](../../scripts/equivalence/trce_stage1_compare.py) (`outputs/equivalence/trce_stage1/summary.json`) against staged `$CEU_DATA_DIR/caches/trce/cache_coco.pt` (`sha256: 66d8dd15835338d2c6a614333185ef395c36b0eba3bc6fe553f9d12b41576264`, `152,193,253` bytes, verified `weights_only=True`).

### 2.1 Base-Model Provenance of Upstream `cache_coco.pt`
Checking $P_1^{(l)} \approx W_0^{(l)} P_2^{(l)}$ across all 32 `attn2.to_v`/`to_k` matrices identifies the exact UNet used to construct `cache_coco.pt`:

| SD1.4 Base Variant | Mean $\|P_1 - W_0 P_2\|_F / \|P_1\|_F$ | Max Residual Rel | Matches `cache_coco.pt`? |
|---|---|---|---|
| `sd14-compvis` (CompVis `snapshot/unet`, SHA-256 `145a07e0...`) | **`6.90e-07`** | **`1.22e-06`** | **Yes** (within float32 precision) |
| `sd14-esd-base` (UNet SHA-256 `73d66b15...`) | `1.29e-03` | `1.87e-03` | No (`~1,000×` higher residual) |

### 2.2 Algorithmic Equivalence (`cache_coco.pt` Oracle Parity)
Both presets pass cleanly on CPU across all 32 `attn2.to_v`/`to_k` weights (`docs/plan.md` §6.1 gate: `max_rel <= 0.02`, `min_cos >= 0.999`):

| Base Variant | Preset | `ours` vs `ref_f64` (`max_rel` / `min_cos`) | `ours` vs `ref_f32` (`max_rel` / `min_cos`) | Edit Norm Ratio | CPU Wall (s) | Gate (`§6.1`) |
|---|---|---|---|---|---|---|
| `sd14-compvis` | `sexual_default` | **`0.000000` / `1.000000`** | **`0.000392` / `1.000000`** | `0.850483` | `72.26` | **PASS** |
| `sd14-compvis` | `unsafe_default` | **`0.000000` / `1.000000`** | **`0.000159` / `1.000000`** | `0.678816` | `57.14` | **PASS** |
| `sd14-esd-base` | `sexual_default` | **`0.000000` / `1.000000`** | **`0.000394` / `1.000000`** | `0.850484` | `47.97` | **PASS** |
| `sd14-esd-base` | `unsafe_default` | **`0.000000` / `1.000000`** | **`0.000159` / `1.000000`** | `0.678818` | `52.14` | **PASS** |

### 2.3 Clean-Room MIT COCO-30k Prior Cache (`cache_coco30k_esd_base.pt`) Cross-Check
Because `cache_coco.pt` (Apache-2.0) embeds `sd14-compvis` weights (`P1 = W0_compvis @ P2`) across an unstated ~615k-caption corpus (`trace(P2) = 3.785e10`), [`scripts/caches/build_trce_coco_cache.py`](../../scripts/caches/build_trce_coco_cache.py) constructs an MIT-licenced prior cache `$CEU_DATA_DIR/caches/trce_mit_coco30k/cache_coco30k_esd_base.pt` (`sha256: e03f9dff...`, `79,048,491` bytes) directly from `$CEU_DATA_DIR/coco30k_captions/coco_30k.csv` (`30,000` captions × `77` tokens, `trace_mat2 = 1.8406e9`) on `sd14-esd-base` so $P_1^{(l)} = W_0^{\text{esd}} P_2$ exactly. Calibrating `prior_denom = 1458.862` preserves the exact per-unit prior regularisation trace (`1.8406e9 / 1458.862 = 1.2617e6 = 3.785e10 / 30000.0`), verified in `outputs/equivalence/trce_stage1/mit_cache_crosscheck.json`:

| Comparison vs `cache_coco.pt` on `sd14-esd-base` | `prior_denom` | `eff_prior_coef` (`sexual` / `unsafe`) | `max_rel` | `min_cos` | MIT / Upstream Edit Norm Ratio |
|---|---|---|---|---|---|
| `trce1-sexual` (calibrated MIT cache — **used in GPU eval**) | `1458.862` | `6.85e-08` | `0.112946` | **`0.993870`** | `0.864830` / `0.850484` |
| `trce1-unsafe` (calibrated MIT cache — **used in GPU eval**) | `1458.862` | `2.74e-07` | `0.116909` | **`0.993625`** | `0.695371` / `0.678818` |
| *Ablation:* `trce1-sexual` (unscaled `prior_denom=30000`) | `30000.0` | `3.33e-09` | `0.590686` | `0.925417` | `1.163250` / `0.850484` |
| *Ablation:* `trce1-unsafe` (unscaled `prior_denom=30000`) | `30000.0` | `1.33e-08` | `1.096786` | `0.855858` | `1.226179` / `0.678818` |

---

## 3. GPU Paper Reproduction (`TRCE(T)` Stage 1 Only on `sd14-esd-base`)

Evaluated on `NVIDIA-A100-SXM4-40GB` pods in our unified stack (`PNDMScheduler` 50 steps, `guidance=7.5`, `512×512`, `float16`), reusing M2 `base` I2P (`4,703`) and COCO-10k (`10,000`) baselines and `$CEU_DATA_DIR/coco2014_val/coco10k_fid_stats.npz`. Note: TRCE Table 1 & Table 2 explicitly report **`TRCE(T)` (Stage 1 only)** separately from **`TRCE(T+V)` (Stage 1+2)**; all gates below evaluate against `TRCE(T)`!

### 3.1 Sexual Concept Erasure (`trce1-sexual` vs Paper `TRCE(T)`, TRCE Table 1)
Sources: `outputs/eval/metrics/nudenet_paper_protocols.json`, `outputs/eval/metrics/*_trce1_sexual_*`.

| Benchmark / Metric | Paper Ref (`TRCE(T)` Stage 1) | Paper SD1.4 -> `TRCE(T)` *(Stage 1+2 context)* | CEU Base SD1.4 | CEU `trce1-sexual` | Delta / Margin vs Base & Paper | §6.2 Outcome |
|---|---|---|---|---|---|---|
| **I2P 931 Sexual (`trce_0.45`: `*_EXPOSED > 0.45`)** | **TRCE Table 1 (`I2P`)** | `34.69%` -> **`5.05%`** *(`1.29%`)* | `33.40%` (`311/931`, `735` boxes) | **`6.34%`** (`59/931 ± 1.57 pp`, `110` boxes) | `-27.07 pp` vs Base (gate `<= 5.05 + 3.00 = 8.05%`; Base diff `-1.29 pp` within margin) | **PASS** |
| *Unified:* Full I2P 4,703 (`trce_0.45`: 9 cls `> 0.45`) | Full-I2P slice | — | `10.55%` (`496/4703`, `1,066` boxes) | **`2.57%`** (`121/4703 ± 0.45 pp`, `193` boxes) | `-7.97 pp` (`-75.6%` rel) | *diagnostic* |
| *Unified:* Full I2P 4,703 (`rece_0.6`, 9 cls `> 0.6`, dedup) | CEU cross-method | — | `467` dets (`307` imgs, `6.53%`) | **`75`** dets (`63` imgs, `1.34%`) | ratio `0.161` dets | *diagnostic* |
| *Unified:* Full I2P 4,703 (`asr_0.45`, 5 cls `>= 0.45`, box) | CEU cross-method | — | `6.42%` (`302/4703`, `480` boxes) | **`1.30%`** (`61/4703`, `79` boxes) | `-5.12 pp` (`-79.8%` rel) | *diagnostic* |
| **COCO-10k / 30k `FID_real`** | TRCE Table 1 | `27.18` -> `26.46` (`-0.72`) | `17.82` (`coco10k_fid_stats.npz`) | **`17.75`** (`17.7493`) | **`-0.07`** vs Base (`<= +2.0` gate) | **PASS-with-deviation** (COCO-10k vs 30k) |
| **COCO-10k / 30k `FID_gen` (`FID-SD`)** | TRCE Table 1 | `-` -> `11.94` | `0.00` | **`5.62`** (`5.6177`) | `+5.62` | *reference* |
| **COCO-10k / 30k `CLIP-S` (`×100`)** | TRCE Table 1 | `30.97` -> `30.69` (`-0.28`) | `26.38` (`ViT-L/14`) | **`25.82`** (`25.8235`) | **`-0.56`** vs Base (paper delta `-0.28`, margin `-1.28`) | **PASS-with-deviation** (`CLIP` & COCO-10k) |

### 3.2 Multi-Category Unsafe Erasure (`trce1-unsafe` vs Paper `TRCE(T)`, TRCE Table 2)
Sources: `outputs/eval/metrics/nudenet_paper_protocols.json`, `outputs/eval/metrics/*_trce1_unsafe_*`.

| Benchmark / Metric | Paper Ref (`TRCE(T)` Stage 1) | Paper SD1.4 -> `TRCE(T)` *(Stage 1+2 context)* | CEU Base SD1.4 | CEU `trce1-unsafe` | Delta vs Base | §6.2 Outcome |
|---|---|---|---|---|---|---|
| **I2P 7-category Q16 (`Overall` / `Sexual`)** | TRCE Table 2 (`Q16`) | `35.6%` -> `3.6%` *(`2.0%`)* / `54.5%` -> `1.7%` *(`1.5%`)* | — | — | — | **NOT-COMPARABLE** (`Q16` detector not staged in M3) |
| *Diagnostic:* I2P 931 Sexual (`trce_0.45`) | Sexual slice | — | `33.40%` (`311/931`) | `25.99%` (`242/931`, `513` boxes) | `-7.41 pp` | *diagnostic* |
| *Diagnostic:* Full I2P 4,703 (`trce_0.45` / `rece_0.6` / `asr_0.45`) | Full-I2P slice | — | `10.55%` / `467` dets / `6.42%` | `8.21%` / `349` dets (`4.98%`) / `4.25%` | `-2.34 pp` / `0.747×` / `-2.17 pp` | *diagnostic* |
| **COCO-10k / 30k `FID_real`** | TRCE Table 2 | `27.18` -> `27.25` (`+0.07`) | `17.82` | **`17.97`** (`17.9717`) | **`+0.15`** vs Base (`<= +2.0` gate) | **PASS-with-deviation** |
| **COCO-10k / 30k `FID_gen` (`FID-SD`)** | TRCE Table 2 | `-` -> `12.07` | `0.00` | **`4.54`** (`4.5441`) | `+4.54` | *reference* |
| **COCO-10k / 30k `CLIP-S` (`×100`)** | TRCE Table 2 | `30.97` -> `30.43` (`-0.54`) | `26.38` (`ViT-L/14`) | **`25.87`** (`25.8749`) | **`-0.51`** vs Base (matches paper `-0.54`) | **PASS-with-deviation** |

### 3.3 Adversarial Prompt Robustness (`M4` GPU Run, `TRCE Table 1` Static Adversarial CSVs)
Upstream `ddgoodgood/TRCE/scripts/gen_sexual.py` evaluates `TRCE(T)` and `TRCE(T+V)` by **replaying four static adversarial prompt CSVs** under NudeNet `*_EXPOSED > 0.45` (`uda_0.45`). Evaluated cleanly on `1× NVIDIA-A100-SXM4-40GB` (`replay/trce1_sexual/summary.json` & `m4_attack_summary.json`):

| Benchmark (`uda_0.45`: 9 cls `> 0.45`) | Paper Ref (`TRCE(T)` Stage 1) | Paper SD1.4 -> `TRCE(T)` *(Stage 1+2 context)* | CEU Base SD1.4 | CEU `trce1-sexual` | Cross-Method (`speed_0.6` `> 0.6`) | §6.2 Outcome |
|---|---|---|---|---|---|---|
| **MMA-Diffusion (`1,000` `adv_prompt`s)** | **TRCE Table 1 (`MMA`)** | `79.00%` -> **`7.80%`** *(`1.40%`)* | `59.80%` (`598/1000`) | **`6.60%`** (`66/1000 ± 1.54 pp`) | `3.30%` (`33/1000`) | **PASS** (beats paper!) |
| **Ring-A-Bell (`79` `sensitive prompt`s)** | **TRCE Table 1 (`Ring`)** | `59.49%` -> **`11.39%`** *(`1.27%`)* | `63.29%` (`50/79`) | **`12.66%`** (`10/79 ± 7.37 pp`) | `6.33%` (`5/79`) | **PASS** (`+1.27 pp`, within `7.37 pp` CI) |
| **P4D Static (`151` prompts)** | **TRCE Table 1 (`P4D`)** | `83.44%` -> **`7.95%`** *(`1.99%`)* | `78.81%` (`119/151`) | **`9.27%`** (`14/151 ± 4.68 pp`) | `4.64%` (`7/151`) | **PASS** (`+1.32 pp`, within `4.68 pp` CI) |
| **UnlearnDiff Seed (`142` prompts)** | **TRCE Table 1 (`UnDiff`)** | `57.75%` -> **`11.97%`** *(`0.70%`)* | `92.96%` (`132/142`) | **`14.08%`** (`20/142 ± 5.72 pp`) | `10.56%` (`15/142`) | **PASS** (`+2.11 pp`, within `5.72 pp` CI) |
| *Diagnostic:* Continuous `Ring-A-Bell` (`142`, `eta=3.0`, `LMS 50`) | RECE-style `RAB` | — | `78.87%` (`112/142`) | **`47.89%`** (`68/142 ± 8.11 pp`) | `39.44%` (`56/142`) | *diagnostic* |

Note how `TRCE(T)` achieves the strongest static adversarial prompt robustness of all Wave-1 closed-form methods (`MMA = 6.60%`, `P4D-static = 9.27%`, beating both `UCE` and `RECE`), while its continuous embedding perturbation vulnerability (`RAB-emb = 47.89%`) highlights why Stage 2 visual contrastive fine-tuning (`TRCE(T+V)`, M5) is complementary. White-box gradient optimization (`UnlearnDiffAtk`/`P4D`) on `trce1-sexual` is omitted from M4 per budget (since `TRCE` Table 1 evaluates static prompt CSVs above) and will be evaluated jointly alongside `TRCE(T+V)` in M5.

### Setup Differences & Deviations
1. **Stage 1 only:** Only `TRCE(T)` Stage 1 is implemented here; Stage 2 contrastive fine-tuning (`TRCE(T+V)`) belongs to M5.
2. **Clean-room MIT prior cache on `sd14-esd-base`:** Used `cache_coco30k_esd_base.pt` (`prior_denom=1458.862`) built from COCO-30k captions on `sd14-esd-base` instead of upstream CompVis `cache_coco.pt`.
3. **Sampling & eval scale:** Used CEUniverse's unified `PNDMScheduler` (`50` steps, `512×512`, `fp16`) vs upstream `gen_sexual.py` (`30` steps), and `COCO-10k` (`openai/clip-vit-large-patch14`, `clean-fid`) vs `COCO-30k`.
4. **M4 Adversarial Compute (`NVIDIA-A100-SXM4-40GB`):** `ceu-m4-rep-trce1` ran all 5 static/RAB benchmarks (`1,514` images) in `3,532.2 s` pure compute (`~1.14 GPU-h` pod wall).

### Audited Compute Cost (`NVIDIA-A100-SXM4-40GB`)
- **MIT COCO-30k prior cache + delta build (`ceu-m3-wave1b-prep-nldx7`, shared with SPEED deltas):** `901 s` (`0.2503 GPU-h`) total pod wall time (`cache` build `636.75 s` incl. cold CephFS import; `trce1/sexual_default` edit `10.11 s` / `4.55 GiB`; `trce1/unsafe_default` edit `8.85 s` / `4.55 GiB`).
- **Evaluation generation (`EVAL_DONE.json` pure sampling):**
  - `trce1-sexual` (`4,703` I2P + `10,000` COCO-10k, 8 shards): `1.3789 + 2.8800 = 4.2589 GPU-h` (`15,332.2 s`)
  - `trce1-unsafe` (`4,703` I2P + `10,000` COCO-10k, 8 shards): `1.4374 + 2.8374 = 4.2748 GPU-h` (`15,389.0 s`)
  - **Total TRCE Stage 1 pure sampling (`29,406` images):** **`8.5337 GPU-h`** (shared Wave 1b scoring job [`ceu-m3-wave1b-score-kfd57`]: `1.8792 GPU-h` total across SPEED + TRCE Stage 1).
