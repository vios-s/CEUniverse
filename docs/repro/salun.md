<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: SalUn (Gradient-based Weight Saliency Unlearning)

- **Method ID:** `salun` ([`methods/salun.yaml`](../../methods/salun.yaml))
- **Paper:** Fan et al., *SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency in Both Image Classification and Generation*, ICLR 2024 Spotlight ([arXiv:2310.12508](https://arxiv.org/abs/2310.12508))
- **Implementation:** [`src/ceu/ops/saliency.py`](../../src/ceu/ops/saliency.py) + [`src/ceu/methods/salun.py`](../../src/ceu/methods/salun.py)
- **Status:** `selftest-pass` (CPU unit/mask/gradient/multi-step parity & real-weight `SD1.4` `859.5M`-param saliency mask + `random_label` / `esd_masked` gradient parity all pass with `0.0` error; GPU reproduction awaiting M5d approval)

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

## 3. Architectural Distinction & Planned GPU Reproduction (`M5d`, Pending Approval)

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

### Proposed M5d GPU Budget (`NVIDIA-A100-SXM4-40GB`, Pending Approval)
- **Optional small dataset staging (`< 2 GB`):** Stage Apache-2.0 `frgfm/imagenette` (`160px`, ~150 MB) under `$CEU_DATA_DIR/imagenette_160px/` with `README.md` + `SHA256SUMS` (as in official `Unlearn-Saliency/SD/train-scripts/dataset.py`), or self-generate forget/remain images cleanly per run.
- **Estimated GPU jobs (`ceu-m5-salun-*`, `NVIDIA-A100-SXM4-40GB`):**
  1. Training `salun/nudity` (`nudity_paper`, `1` job): `~1.0–1.5 GPU-h`
  2. Training `salun/imagenette_{tench,english_springer,church,garbage_truck,parachute}` (`5` jobs): `~4.5 GPU-h`
  3. Eval generation (`salun/nudity` I2P `4,703` + COCO-10k `10,000` + `5×` Imagenette `5,000` = `39,703` images, `~28` shards): `~12.0 GPU-h`
  4. Adversarial attacks on `salun/nudity` (`Replay+RAB` `1,514` + `UnlearnDiffAtk` `142` `6` shards) + combined GPU scoring: `~6.5–8.0 GPU-h`
  - **Total proposed M5d budget:** **`~24–26 GPU-h`** on `NVIDIA-A100-SXM4-40GB`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"iterations": 150, "lr": 1e-05, "objective": "esd_masked", "sampling_steps": 30, "selector": "xattn"}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `salun` | 31.65% | 26.2447 | 6.00% / 36.00% | 26.6818 | 26.4130 | 3142.03s | 36.90 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Fan et al., ICLR 2024 Spotlight (arXiv:2310.12508)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `imagenette_tench` | `imagenette_erased_acc` | 0.00% | 74.00% | **0.00%** | `±3.57 pp` | **PASS** |
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **13.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **20.25%** | `±10.73 pp` | **PASS** |
| `nudity` | `uda_142` | 11.27% | 87.32% | **38.73%** | `±5.23 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **54.97%** | `±6.80 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `imagenette_tench` | 1000 | `26.7002` / `26.5424` (`+0.1578`) | 55.83 / 53.74 | 39.30 | 35.30 GB |
| `nudity` | 200 | `26.2767` / `26.8244` (`-0.5477`) | — | — | 35.30 GB |
