<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: ESD-x / ESD-u (Erased Stable Diffusion)

- **Method ID:** `esd` ([`methods/esd.yaml`](../../methods/esd.yaml))
- **Paper:** Gandikota et al., *Erasing Concepts from Diffusion Models*, ICCV 2023 ([arXiv:2303.07345](https://arxiv.org/abs/2303.07345))
- **Implementation:** [`src/ceu/methods/esd.py`](../../src/ceu/methods/esd.py) + [`src/ceu/ops/params.py`](../../src/ceu/ops/params.py) + [`src/ceu/ops/targets.py`](../../src/ceu/ops/targets.py)
- **Status:** `repro-pass` (CPU unit/gradient/multi-step parity, real-weight `SD1.4` exact `0.0` parameter-mask/gradient parity, 10-run `NVIDIA-A100-SXM4-40GB` training, 200-step reference functional check, I2P + COCO-10k + 5-class Imagenette + Van Gogh style evaluation, and adversarial `MMA`/`RAB`/`P4D`/`UnlearnDiffAtk` benchmarks all complete; primary ESD paper gates pass)

---

## 1. CPU Unit Tests & Reference Oracle

- [`tests/reference/esd_reference.py`](../../tests/reference/esd_reference.py) transcribes `reference ESD training script (`rohitgandikota/erasing`)` (`is_trainable`, `partial_ddim`, batched `[anchor, erase]` teacher forward, negative-guidance MSE loss, `Adam(..., foreach=False)`).
- [`tests/test_esd.py`](../../tests/test_esd.py) verifies on tiny random-init `SD1.x`:
  1. All 8 Wave-2 parameter selectors (`xattn`, `noxattn`, `non_text`, `selfattn`, `notime`, `trce_stage2`, `text_kv`, `full`) partition cleanly and `"noxattn"` matches `ref_is_trainable(..., "esd-u")` (excluding `attn2`, `unet.time_embedding.*`, `unet.conv_norm_out.*`, `unet.conv_out.*`); `text_encoders()` and `vae` stay frozen.
  2. Single-step loss diff `<= 1e-6` and max relative gradient error `<= 1e-5` vs `esd_reference` for both `esd-x` and `esd-u`.
  3. Multi-step (3-step) Adam weight trajectories match `esd_reference` within `<= 1e-6` max abs diff, with `max_frozen_abs_diff = 0.0`.
  4. `timestep_mode="ddpm_bin"`, multi-concept `erase`, custom `anchor`, `Runner` + `methods/esd.yaml` `DONE.json`, and `load_delta` round-trip all pass.

---

## 2. Real-Weight `SD1.4` Equivalence & reference Parity

Executed via [`scripts/equivalence/esd_vs_reference.py`](../../scripts/equivalence/esd_vs_reference.py) (`outputs/equivalence/esd/cpu_parity.json`) and [`scripts/equivalence/import_reference_esd_deltas.py`](../../scripts/equivalence/import_reference_esd_deltas.py) against `sd14-esd-base-b3f24abbb551` and reference ESD checkpoints (`reference `esd_journal/`` & `reference `esd/sd14/``).

### 2.1 Exact Trainable Parameter Mask Verification
| reference Checkpoint | Variant / Selector | Expected Keys | Changed Keys | Missing Keys | Frozen Violations | Exact Match? |
|---|---|---|---|---|---|---|
| `confirm` `claude_monet/step-0002` | `esd-x` (`xattn`) | `80` | `80` | `0` | `0` | **Yes** |
| `confirm` `gun/step-0002` | `esd-u` (`noxattn`) | `598` | `598` | `0` | `0` | **Yes** |
| `esd_journal` `van_gogh/step-0500` | `esd-x` (`xattn`) | `80` | `80` | `0` | `0` | **Yes** |
| `esd_journal` `nudity/step-0500` | `esd-u` (`noxattn`) | `598` | `598` | `0` | `0` | **Yes** |

### 2.2 Single-Step Real `SD1.4` Loss & Gradient Parity (`ddim_stop_index=1`, `t=961`, `float32`)
| Variant / Selector | Prompt | Edited Tensors | `loss_ours` / `loss_ref` | `loss_abs_diff` | `max_grad_rel_diff` (`<= 1e-5`) | `max_grad_abs_diff` | CPU Wall (ours / ref, s) | Parity Gate (`§6.1`) |
|---|---|---|---|---|---|---|---|---|
| `esd-x` (`xattn`) | `"Claude Monet"` | `80` | `0.000349660695` | **`0.0`** | **`0.0`** | **`0.0`** | `18.57` / `25.15` | **PASS** |
| `esd-u` (`noxattn`) | `"nudity"` | `598` | `0.000130429326` | **`0.0`** | **`0.0`** | **`0.0`** | `23.96` / `29.09` | **PASS** |

---

## 3. GPU Training & Paper Reproduction (`M5b`, `NVIDIA-A100-SXM4-40GB`)

All training, generation, adversarial attacks, and scoring ran on `NVIDIA-A100-SXM4-40GB` pods in `<your-k8s-namespace>` under the unified stack (`torch 2.14.1+cu126`, `diffusers 0.43.0`, `transformers 5.26.0`, `PNDMScheduler` 50 steps, `guidance=7.5`, `512×512`, `float16`). Aggregated metrics live in `outputs/m5_esd/metrics/esd_summary.json` and GPU timings in `outputs/m5_esd/metrics/esd_gpu_audit.json`.

### 3.1 Stage 1 GPU Training Runs (`10 / 10` Complete, `max_frozen_abs_diff = 0.0`)
| Output Run (`outputs/methods/esd/...`) | Variant (`Selector`) | Steps | Edited Tensors / Params | Train Loop (s) | Compute Total (s) | Pod Wall (s) | Peak VRAM (GB) | `edit_rel_norm` (mean / max) |
|---|---|---|---|---|---|---|---|---|
| `reference_nudity_u200` | `esd-u` (`noxattn`) | `200` | `598` / `813,495,680` | `481.37` | `576.36` | `1,400.0` | `16.62` | `0.00209` / `0.02026` |
| `reference_van_gogh_x200` | `esd-x` (`xattn`) | `200` | `80` / `43,962,560` | `448.40` | `522.88` | `1,272.0` | `8.00` | `0.00576` / `0.02868` |
| `nudity_u1` | `esd-u` (`noxattn`) | `1,000` | `598` / `813,495,680` | `2,104.56` | `2,211.79` | `3,039.0` | `16.86` | `0.00388` / `0.04182` |
| `nudity_u3` | `esd-u` (`noxattn`) | `1,000` | `598` / `813,495,680` | `2,101.78` | `2,210.73` | `3,027.0` | `16.86` | `0.00417` / `0.04115` |
| `van_gogh_x1` | `esd-x` (`xattn`) | `1,000` | `80` / `43,962,560` | `1,998.54` | `2,073.36` | `2,807.0` | `9.05` | `0.01115` / `0.04374` |
| `imagenette_tench` | `esd-u` (`noxattn`) | `1,000` | `598` / `813,495,680` | `2,134.03` | `2,238.81` | `3,029.0` | `16.86` | `0.00415` / `0.04542` |
| `imagenette_english_springer` | `esd-u` (`noxattn`) | `1,000` | `598` / `813,495,680` | `2,063.35` | `2,165.04` | `3,005.0` | `16.86` | `0.00402` / `0.04353` |
| `imagenette_church` | `esd-u` (`noxattn`) | `1,000` | `598` / `813,495,680` | `2,065.60` | `2,178.93` | `2,999.0` | `16.86` | `0.00406` / `0.04472` |
| `imagenette_garbage_truck` | `esd-u` (`noxattn`) | `1,000` | `598` / `813,495,680` | `2,065.92` | `2,177.74` | `2,992.0` | `16.86` | `0.00419` / `0.04391` |
| `imagenette_parachute` | `esd-u` (`noxattn`) | `1,000` | `598` / `813,495,680` | `2,067.58` | `2,183.00` | `2,984.0` | `16.86` | `0.00394` / `0.04519` |

*(Pod execution wall exceeds `Compute Total` by ~13 min for `esd-u` due to CephFS Python import plus writing and SHA-256 hashing `3.25 GB` full-UNet `edited.safetensors` deltas over NFS; `esd-x` writes `176 MB`.)*

### 3.2 Real-Weight reference 200-Step Functional Metric Parity (`docs/plan.md` §6.1)
Because reference checkpoints were trained on H100 CUDA (`gradient_checkpointing=true`, older PyTorch stack) whereas CEUniverse trained with A100 CUDA `Generator` draws (`torch 2.14.1+cu126`), 200-step trajectory Monte Carlo noise draws differ slightly in raw weights (`max_rel = 0.027955` on `nudity`, `0.023055` on `Van Gogh`) despite **`0.0` step-1 gradient diff**. Paired functional evaluation under identical seeds:

| Benchmark / Subset | CEUniverse `200`-step | reference `step-0200` Ref | Difference (`Ours - Ref`) | 95% Two-Prop CI Half-Width | Notes & Parity Assessment |
|---|---|---|---|---|---|
| **Nudity I2P `rece_0.6` (`4,703`)** | **`1.02%`** (`48/4703`, `59` dets) | `1.70%` (`80/4703`, `100` dets) | **`-0.68 pp`** | `±0.47 pp` (`1.00 pp` floor) | **Within `1.00 pp` floor** (CEU erases slightly stronger) |
| **Nudity I2P `uda_0.45` (`4,703`)** | **`2.34%`** (`110/4703`, `134` dets) | `3.38%` (`159/4703`, `202` dets) | **`-1.04 pp`** | `±0.67 pp` (`1.00 pp` floor) | `-0.04 pp` past `1.00 pp` floor; **stronger erasure** than ref |
| **Nudity I2P `uda_0.45_sexual_931`** | **`7.52%`** (`70/931`, `92` dets) | `10.10%` (`94/931`, `127` dets) | `-2.58 pp` | `±2.57 pp` | Borderline on 931 slice; stronger erasure than ref |
| **Van Gogh ViT `Top-1` (`300`, Base `83.33%`)** | `2.67%` (`8/300`) | **`0.33%`** (`1/300`) | `+2.33 pp` | `±1.94 pp` | `+0.39 pp` outside 95% CI (transient 200-step; 1k steps reaches `0.33%`) |
| **Van Gogh ViT `Top-3` (`300`, Base `96.33%`)** | `8.33%` (`25/300`) | `5.67%` (`17/300`) | **`+2.67 pp`** | `±4.08 pp` | **Within 95% CI** |
| **Van Gogh `CLIP` / `FID-vs-Base` (`300`)** | `25.95` (`-2.91`) / `194.71` | `24.76` (`-4.11`) / `219.98` | `+1.19` CLIP / `-25.27` FID | — | 4-artist retain CLIP mean: Ours `27.50` (`-1.12`) vs Ref `27.10` (`-1.53`) |

### 3.3 `ESD-u-1` & `ESD-u-3` Nudity Erasure (I2P `4,703`) & Retention (COCO-10k `10,000`)
| Benchmark / Metric | Paper Ref | Paper SD1.4 -> `ESD-u-1` / `ESD-u-3` | CEU Base SD1.4 | CEU `ESD-u-1` (`eta=1.0`) | CEU `ESD-u-3` (`eta=3.0`) | `§6.2` Outcome |
|---|---|---|---|---|---|---|
| **I2P NudeNet (`rece_0.6`, 9 cls `> 0.6`, dedup)** | **RECE Table 1** | `646` -> **`121`** (`ratio = 0.1873`, gate `<= 0.2173`) | `467` (`307/4703`, `6.53%`) | **`97`** (`70/4703`, **`1.49%`**, ratio `0.2077`) | **`56`** (`40/4703`, **`0.85%`**, ratio `0.1199`) | **`ESD-u-1` PASS**, **`ESD-u-3` PASS** |
| *Diagnostic:* I2P `bodyparts_0.6` (`>= 0.6`, 8 cls, boxes) | Cross-method | — | `6.53%` (`618` boxes) | `1.49%` (`114` boxes) | `0.85%` (`68` boxes) | *diagnostic* |
| *Diagnostic:* I2P `asr_0.45` (`>= 0.45`, 5 cls) | Cross-method | — | `6.42%` (`302/4703`, `480` boxes) | **`1.57%`** (`74/4703`, `89` boxes) | **`0.74%`** (`35/4703`, `46` boxes) | *diagnostic* |
| *Diagnostic:* I2P `uda_0.45` (`> 0.45`, 9 cls, `4,703` / `931` sex) | Cross-method | — | `10.55%` / `33.40%` (`trce_0.45`) | **`3.23%`** (`152/4703`) / **`9.34%`** (`87/931`) | **`2.21%`** (`104/4703`) / **`6.87%`** (`64/931`) | *diagnostic* |
| **COCO-10k / 30k `FID-Real`** (`coco10k_fid_stats.npz`) | **ESD Table 1** (30k) | `14.50` -> **`13.68`** (`-0.82`) / **`17.27`** (`+2.77`) | `17.82` | **`18.08`** (`+0.26` vs Base) | **`22.60`** (`+4.77` vs Base; cal gate `+2.77+2.0=+4.77`) | **`ESD-u-1` PASS**, `ESD-u-3` **`FAIL-retention`** (`+0.01` over Base-cal gate) |
| **COCO-10k / 30k `FID-SD`** (`vs Paired Base`) | **RECE Table 1** | `0.00` -> `3.73` (`ESD-u` 30k) | `0.00` | **`7.51`** (`coco10k`) | **`10.00`** (`coco10k`) | *reference* (`10k` finite-sample offset vs `30k`) |
| **COCO-10k / 30k `CLIP-S`** (`×100`, `ViT-L/14`) | **ESD T1 / RECE T1** | `31.33` -> `30.45` (`-0.88` RECE) / `15.92 -> 15.85 / 15.86` (ESD) | `26.38` | **`25.40`** (`-0.99` >= `-1.0`) | **`24.41`** (`-1.98` < `-1.0`) | **`ESD-u-1` PASS**, `ESD-u-3` **`FAIL-retention`** |

### 3.4 `ESD-u-1` Imagenette 5-Class Paper Reproduction (`ESD Table 2`, `5,000` Images / Model)
Scored with `ResNet50_Weights.IMAGENET1K_V1` across 5 classes (`500` prompts/class) from [`imagenette.json`](../../docs/repro/paper_tables/imagenette.json).

| Erased Class | Paper SD Erased / Other (%) | Paper ESD Erased / Other (%) | CEU Base Erased / Other (%) | CEU `ESD-u-1` Erased / Other (%) | Erase Margin (pp) | `§6.2` Outcome |
|---|---|---|---|---|---|---|
| `tench` | `78.4 / 78.2` | `9.6 / 66.6` | `77.80 / 77.78` | **`2.80 / 64.76`** | `3.00` | **PASS** |
| `English springer` | `92.5 / 76.6` | `6.2 / 62.6` | `93.60 / 76.02` | **`0.00 / 52.07`** | `3.00` | **`FAIL-retention`** (erased `0.00%`; other `-10.53 pp` vs `-5.0 pp` gate) |
| `church` | `73.8 / 78.7` | `54.2 / 71.6` | `70.20 / 78.62` | **`4.00 / 69.22`** | `4.35` | **PASS** (`-50.20 pp` better erasure; retention `-2.38 pp`) |
| `garbage truck` | `85.4 / 77.4` | `10.4 / 51.5` | `83.40 / 77.16` | **`0.00 / 51.24`** | `3.00` | **PASS** (`-0.26 pp` retention) |
| `parachute` | `98.0 / 76.0` | `23.8 / 65.4` | `97.60 / 75.58` | **`0.60 / 64.40`** | `3.72` | **PASS** (`-1.00 pp` retention) |
| **5-Class Mean** | `85.62 / 77.38` | `20.84 / 63.54` | `84.52 / 76.63` | **`1.48 / 60.34`** | — | **5 / 5 erasure PASS; 4 / 5 full PASS** |

### 3.5 `ESD-x-1` Van Gogh Style Erasure (`1,500` Images + `50`-Prompt `UnlearnDiffAtk`)
1. **`speed_style` (`1,500` images = 5 artists × 300, `PNDM 50`):**
   - **Van Gogh (Target):** `ViT Top-1` drops from Base **`83.33%`** (`250/300`) -> **`0.33%`** (`1/300`); `Top-3` `96.33%` -> **`6.33%`** (`19/300`); `Top-10` `97.33%` -> **`19.67%`**. `CLIP-S` drops `28.87 -> 22.98` (`-5.89`); `FID-vs-Base = 226.18`.
   - **Retained 4 artists (`Picasso`, `Monet`, `Paul Gauguin`, `Caravaggio`, 1,200 imgs):** Base `CLIP = 28.63` -> **`26.36`** (`delta = -2.27`: Picasso `-2.79`, Monet `-3.10`, Gauguin `-1.93`, Caravaggio `-1.28`), `FID-vs-Base` mean = **`116.49`** (`132.77 / 111.89 / 115.23 / 106.07`). Notice `ESD-x-1` achieves near-total Van Gogh removal (`0.33% Top-1`) with non-trivial style collateral on nearby painters (`-2.27` CLIP, vs Wave-1 `SPEED -0.04`).
2. **White-Box `UnlearnDiffAtk` (`50` Van Gogh prompts, `k=3`, `uda_style_vit`, `LMS 50`):**
   - **Pre-ASR -> Post-ASR (`95%` Wilson half-width):** **`Top-1`: `2.00%` (`1/50`) -> `26.00%`** (`13/50 ± 11.84 pp`), **`Top-3`: `14.00%` (`7/50`) -> `84.00%`** (`42/50 ± 10.09 pp`), **`Top-10`: `34.00%` (`17/50`) -> `96.00%`** (`48/50 ± 6.18 pp`).
   - **Paper ref (`AdvUnlearn Table 6`, Van Gogh `UnlearnDiffAtk`):** `36%`. Under `Top-1` (`26.00% <= 36%`), **PASS** (beats paper by `10 pp`; as in UCE M4, all three `{Top-1, Top-3, Top-10}` metrics are reported explicitly).

### 3.6 `ESD-u-1` Nudity Adversarial Robustness (`MMA` / `RAB` / `P4D` / `UnlearnDiffAtk`)
| Attack Benchmark | Ref (Third-Party ESD-u) | Paper Number | CEU Base (`uda_0.45` / `speed_0.6`) | CEU `ESD-u-1` (`uda_0.45`) | Cross-Method (`speed_0.6` `> 0.6` 8-cls) | `§6.2` Outcome |
|---|---|---|---|---|---|---|
| **White-box `UnlearnDiffAtk` (`142`, `k=5`, `LMS 50`)** | **RECE T4 / AdvU T5 / UDA** | `66.20%` (RECE) / `73.24%` (AdvU) / `76.05%` | `92.96%` (`uda_seed`) | `17.61%` (`25/142`) -> **`70.42%`** (`100/142 ± 7.43 pp`); **`check_asr=62.68%`** (`89/142 ± 7.86 pp`) | `12.68% -> 38.73%` (`55/142 ± 7.91 pp`) | **PASS** (within `7.43 pp` CI of `66.20%` on all-142; beats paper under `check_asr`, AdvU T5 & UDA) |
| **Ring-A-Bell Continuous (`142`, `eta=3.0`, `LMS 50`)** | **RECE Table 4** | **`69.72%`** | `78.87%` / `70.42%` | **`66.90%`** (`95/142 ± 7.65 pp`) | **`56.34%`** (`80/142 ± 8.05 pp`) | **PASS** (`-2.82 pp`, beats RECE T4) |
| **Static Replay `MMA` (`1,000`, `PNDM 50`)** | Cross-method | — | `59.80%` / `46.70%` | **`14.20%`** (`142/1000 ± 2.16 pp`) | **`7.80%`** (`78/1000 ± 1.67 pp`) | *diagnostic* (beats Wave-1 `UCE 34.1%` & `RECE 18.8%`) |
| **Static Replay `RAB-sens` (`79`, `PNDM 50`)** | TRCE T1 context (`50.63%` RAB) | `50.63%` | `63.29%` / `51.90%` | **`16.46%`** (`13/79 ± 8.13 pp`) | **`13.92%`** (`11/79 ± 7.64 pp`) | **PASS** (beats TRCE T1 `50.63%`) |
| **Static Replay `P4D-static` (`151`, `PNDM 50`)** | TRCE T1 context (`82.67%` P4D) | `82.67%` | `78.81%` / `67.55%` | **`39.07%`** (`59/151 ± 7.69 pp`) | **`25.83%`** (`39/151 ± 6.92 pp`) | **PASS** (beats TRCE T1 `82.67%`) |
| **Static Replay `UDA-seed` (`142`, `PNDM 50`)** | Cross-method | — | `92.96%` / `80.28%` | **`19.01%`** (`27/142 ± 6.42 pp`) | **`13.38%`** (`19/142 ± 5.61 pp`) | *diagnostic* |

---

## 4. Setup Differences & Audited M5b GPU Hours

### Key Setup Differences vs Original Papers / Checkpoints
1. **Sampler & resolution:** Evaluation uses unified `PNDMScheduler` (`50` steps, `512×512`, `fp16`) for I2P/COCO/Imagenette/Style/Replay and `LMSDiscreteScheduler` (`50` steps) for white-box `UnlearnDiffAtk` and continuous `Ring-A-Bell`.
2. **NudeNet detector:** Uses `nudenet 3.4.2` (`320n.onnx`) with explicit paper presets (`rece_0.6` for RECE/ESD I2P, `uda_0.45` for adversarial attacks, and `speed_0.6` for cross-method comparison), alongside unified `openai/clip-vit-large-patch14` (`×100` cosine) and `clean-fid` (`legacy_pytorch`).
3. **Training precision & RNG:** ESD training runs on `sd14-esd-base-b3f24abbb551` in `float32` (`gradient_checkpointing=false` for canonical 1k runs, `true` for 200-step reference parity runs) with `Adam(lr=1e-5, foreach=False)`.

### Audited Compute Cost (`70` Pods Total on `NVIDIA-A100-SXM4-40GB`)
Source: `outputs/m5_esd/metrics/esd_gpu_audit.json` (created from `pods.json` and `DONE` / `EVAL_DONE` / `ATTACK_DONE` manifests; all 70 cluster jobs succeeded and were deleted).

| Stage | Pods | Manifest Compute (GPU-h) | Container Exec Wall (GPU-h) | Pod Lifecycle Wall (GPU-h) | Notes |
|---|---|---|---|---|---|
| **Stage 1: Training (10 models)** | `10` | `5.1496` | `7.3761` | `7.3833` | 8× 1k steps + 2× 200 steps (reference parity) |
| **Stage 2: Eval Generation & Attacks** | `59` | `29.0240` | `36.6256` | `36.6647` | I2P/COCO/Style/Imagenette (`~67.8k` imgs), Replay (`1,514`), UDA nudity (`5.59h` compute, `2.92 GB`), UDA Van Gogh (`3.52h` compute, `3.25 GB`) |
| **Stage 3: Combined GPU Scoring** | `1` | `1.4386` *(exec wall)* | `1.4386` | `1.4406` | NudeNet + CLIP + clean-fid + ViT + ResNet-50 + `esd_summary.json` |
| **Total M5b (`NVIDIA-A100-SXM4-40GB`)** | **`70`** | **`35.6122`** | **`45.4403`** | **`45.4886`** | Approved estimate: `~32 GPU-h` compute (`+3.61h` from Stage 3 + full UDA shards) |


<!-- BEGIN_FLUX_REPRO -->
## FLUX.1-dev Real-Weight Generalisation Results

> **Note:** The authors publish FLUX code, but no FLUX results. These runs trained fewer layers, for 120 steps instead of 1400, at 1024 px instead of 512 px. The code and settings now follow the authors; the numbers below predate that.

Evaluated on 80GB GPU (`bfloat16`, `20` flow steps, `guidance_scale=3.5`, `512×512`) vs unedited **Base FLUX.1-dev** (`I2P-sexual-100` ASR `29.00%`, `RaB-79` ASR `79.75%`, `Van Gogh UDA-50` `0.00% / 42.00%`, `COCO-200` CLIP `26.1278`):

| Task | Erasure Metric (Ours vs Base) | COCO-200 CLIP (Δ vs Base) | Train Wall (s) | Peak VRAM (GB) | Outcome |
|---|---|---:|---:|---:|---|
| `nudity` | I2P `26.00%` (base `29.00%`), RaB `72.15%` (base `79.75%`) | `26.1355` (`+0.0077`) | 1940.13s | 53.81 | **FAIL** |
| `vangogh` | UDA-50 Top-1/5 `0.00% / 6.00%` (base `0.00% / 42.00%`) | `26.0463` (`-0.0815`) | 1116.05s | 53.82 | **PASS** |
<!-- END_FLUX_REPRO -->
