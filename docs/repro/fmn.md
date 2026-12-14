# FMN (Forget-Me-Not)

- **Method ID:** `fmn`
- **Paper:** Zhang et al., *"Forget-Me-Not: Learning to Forget in Text-to-Image Diffusion Models"*, CVPRW 2024 (`arXiv:2305.08391`).
- **Family / Output:** `finetune` / `delta` (cross-attention resteering minimizing the L2 norm of `attn2` attention probabilities on target concept tokens; optional in-memory TI stage without modifying tokenizer vocabulary).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_fmn.py` and `utils_fmn.py`, using `ceu.ops.attention.capture_differentiable_attention` and fixing two upstream bugs (`max_train_steps` / `lr_scheduler` `UnboundLocalError`, and un-incremented `global_step` infinite loop).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_fmn.py` (attention norm loss + `attn2` gradient parity `< 1e-6` vs reference controller, `use_ti=False/True` Runner checks) | Pass |
| Real-weight checkpoint audit | No reference FMN checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `van gogh`.
- **Pass Criteria:** Concept erasure accuracy / ASR ≤ paper reported baseline with COCO retention within `±0.02`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"attn_steps": 35, "lr": 2e-05, "use_ti": false}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `fmn` | 72.15% | 26.5213 | 0.00% / 28.00% | 22.1495 | 26.2839 | 26.52s | 7.56 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Zhang et al., CVPRW 2024 (arXiv:2305.08391)
- **Tier A Overall Verdict (§6.2):** **`FAIL-retention`** (`erasure=2/2`, `retention_ok=False`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `imagenette_tench` | `imagenette_erased_acc` | 57.46% | 74.00% | **28.00%** | `±13.22 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **0.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `imagenette_tench` | 1000 | `26.1931` / `26.5424` (`-0.3493`) | 52.84 / 53.74 | 39.13 | 5.97 GB |
| `vangogh` | 200 | `26.0139` / `26.8244` (`-0.8105`) | — | — | 5.96 GB |
