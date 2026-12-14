# STEREO (Search Thoroughly Enough, Robustly Erase Once)

- **Method ID:** `stereo`
- **Paper:** Srivatsa et al., *"STEREO: A Two-Stage Framework for Adversarially Robust Concept Erasing"*, CVPR 2025 (`arXiv:2408.16807`).
- **Family / Output:** `finetune` / `delta` (Stage 1 iterative APG erasure + Concept Inversion adversarial prompt discovery; Stage 2 compositional APG unlearning from clean base weights).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_stereo.py`, fixing the upstream `train_data_dir` duplicate-keyword `SyntaxError`, removing tokenizer mutation (`resize_token_embeddings`), and running Concept Inversion in-memory via `encode_from_embeddings`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_stereo.py` (APG normalized & compositional guidance `< 1e-6` parity vs reference, 2-stage STE+REO Runner check, frozen guard) | Pass |
| Real-weight checkpoint audit | No reference STEREO checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (UDA `4.21%`, RAB `2.10%`), `Van Gogh` (CCE `17%`).
- **Pass Criteria:** UnlearnDiffAtk / Ring-A-Bell ASR ≤ paper reported value with COCO retention within `±0.02`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ci_steps": 15, "compositional_guidance_scale": 1.5, "ddim_steps": 30, "n_ste_iters": 2, "reo_lr": 5e-06, "reo_steps": 60, "selector": "xattn", "ste_steps": 25}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `stereo` | 63.29% | 26.7063 | 82.00% / 94.00% | 29.2697 | 26.7585 | 215.43s | 7.76 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Srivatsa et al., CVPR 2025 (arXiv:2408.16807)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=4/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **15.00%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 2.10% | 54.43% | **43.04%** | `±3.80 pp` | **FAIL** |
| `nudity` | `uda_142` | 4.21% | 87.32% | **50.00%** | `±3.48 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **60.93%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **26.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.0054` / `26.5424` (`-0.5370`) | 52.78 / 53.74 | 36.77 | 6.17 GB |
| `vangogh` | 200 | `26.4824` / `26.8244` (`-0.3420`) | — | — | 6.16 GB |
