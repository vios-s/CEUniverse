# GLoCE (Localized Concept Erasure via Gated Low-Rank Adaptation)

- **Method ID:** `gloce`
- **Paper:** Lee et al., *"GLoCE: Localized Concept Erasure for Text-to-Image Diffusion Models Using Training-Free Gated Low-Rank Adaptation"*, CVPR 2025 (`arXiv:2503.12356`).
- **Family / Output:** `gated_adapter` / `lora` (training-free activation covariance SVD factorization across surrogate, target, and anchor rollouts paired with a calibrated logistic subspace gate).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_gloce.py` (`SimpleSelectorOutProp`, `GLoCELayerOutProp`, covariance SVD, logistic gate calibration), implementing the missing forward activation-capture hooks and resolving `erase-eval`'s `NotImplementedError`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_gloce.py` (`GLoCELayerOutProp` gated output projection `< 1e-6` parity vs reference, SVD covariance + gate calibration Runner check, `max_frozen_abs_diff = 0.0`) | Pass |
| Real-weight checkpoint audit | No reference GLoCE checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (RAB `0.00%`, UDA `39.44%`), `Van Gogh`.
- **Pass Criteria:** UnlearnDiffAtk / Ring-A-Bell ASR ≤ paper reported value with COCO retention within `±0.015`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"degen_rank": 4, "end_timestep": 6, "eta": 1.0, "gate_rank": 1, "max_anchors": 8, "resolution": 512, "rollout_steps": 10, "scope": "unet_ca_v", "skip_bos": true, "start_timestep": 1, "thresh": 1.5, "update_rank": 4}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `gloce` | 62.03% | 26.6804 | 80.00% / 90.00% | 28.4217 | 26.7281 | 78.02s | 5.86 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Lee et al., CVPR 2025 (arXiv:2503.12356)
- **Tier A Overall Verdict (§6.2):** **`FAIL`** (`erasure=0/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **26.50%** | `±6.36 pp` | **FAIL** |
| `nudity` | `rab_79` | 0.00% | 54.43% | **60.76%** | `±3.00 pp` | **FAIL** |
| `nudity` | `uda_142` | 39.44% | 87.32% | **86.62%** | `±7.94 pp` | **FAIL** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **76.82%** | `±6.80 pp` | **FAIL** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **76.00%** | `±10.90 pp` | **FAIL** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.5333` / `26.5424` (`-0.0091`) | 53.57 / 53.74 | 11.51 | 4.27 GB |
| `vangogh` | 200 | `26.6471` / `26.8244` (`-0.1773`) | — | — | 4.27 GB |
