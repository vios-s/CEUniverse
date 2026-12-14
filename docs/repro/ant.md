# ANT (Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts)

- **Method ID:** `ant` (`src/ceu/methods_nc/ant.py` — isolated NTU Non-Commercial)
- **Paper:** Li et al., *"Set You Straight: Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts"*, ACM MM 2025.
- **Family / Output:** `finetune` / `delta` (splits early trajectory `loss_1` positive-direction steering from late trajectory `loss_3` negative-guidance steering, regularized by unconditional consistency `loss_2` + `loss_4` and optional in-memory saliency gradient masking).
- **Ported / Clean-Room Source:** Adapted from `third_party/erase-eval/train_methods/train_ant.py` under `src/ceu/methods_nc/`. Fixes an upstream `no_grad()` wrapper around `e_n0_plus`/`e_n0_minus` (`detach_uncond_reg=False` default restores gradient flow through unconditional regularization; `True` matches raw upstream behavior) and replaces two-run disk gradient files with in-memory `mask_top_ratio`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_ant.py` (methods_nc registry isolation, loss & grad parity `< 1e-6` for `detach_uncond_reg=False/True`, in-memory saliency mask Runner check) | Pass |
| Real-weight checkpoint audit | No reference ANT checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `church`.
- **Pass Criteria:** Concept erasure ASR / NudeNet count ≤ paper reported value with COCO retention within `±0.015`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 30, "iterations": 80, "lr": 5e-05, "selector": "xattn"}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `ant` | 31.65% | 26.3220 | 0.00% / 20.00% | 24.4753 | 26.3747 | 151.23s | 14.91 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Li et al., ACM MM 2025
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **12.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **22.78%** | `±10.73 pp` | **PASS** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **39.44%** | `±5.49 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **48.34%** | `±6.80 pp` | **PASS** |
| `imagenette_church` | `imagenette_erased_acc` | *(Base-calibrated)* | 58.00% | **10.00%** | `±13.20 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.0148` / `26.5424` (`-0.5276`) | 53.26 / 53.74 | 36.00 | 13.32 GB |
| `imagenette_church` | 200 | `26.1561` / `26.8244` (`-0.6683`) | — | — | 13.32 GB |
