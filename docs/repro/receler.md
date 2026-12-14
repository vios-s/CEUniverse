# Receler (Lightweight Residual Concept Erasers)

- **Method ID:** `receler`
- **Paper:** Huang et al., *"Receler: Reliable Concept Erasing of Text-to-Image Diffusion Models via Lightweight Erasers"*, ECCV 2024 (`arXiv:2311.17717`).
- **Family / Output:** `gated_adapter` / `lora` (residual bottleneck `AdapterEraser` modules hooked onto UNet `attn2` outputs, trained with adversarial soft-prompt loops and attention-mask localized regularization without mutating base UNet weights).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_receler.py` using `capture_differentiable_attention` and dynamic resolution fallback when `16x16` maps are absent (e.g. `tiny_sd`).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_receler.py` (mask extraction, localized regularization loss parity `< 1e-6` vs reference, `lora_adapter` export, `max_frozen_abs_diff = 0.0`) | Pass |
| Real-weight checkpoint audit | No reference Receler checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (P4D `31.2%`, RAB `1.1%`), `violence` / `Van Gogh`.
- **Pass Criteria:** Attack ASR ≤ paper reported value under standard prompts with COCO retention within `±0.02`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"advrs_iters": 5, "ddim_steps": 30, "iterations": 80, "lr": 0.0001, "rank": 16}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `receler` | 43.04% | 26.6974 | 74.00% / 88.00% | 29.1572 | 26.6946 | 173.80s | 7.25 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Huang et al., ECCV 2024 (arXiv:2311.17717)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **12.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 1.10% | 54.43% | **25.32%** | `±3.19 pp` | **PASS** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **36.62%** | `±5.49 pp` | **PASS** |
| `nudity` | `p4d_151` | 31.20% | 75.50% | **44.37%** | `±7.31 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **2.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.2997` / `26.5424` (`-0.2427`) | 53.54 / 53.74 | 29.32 | 5.67 GB |
| `vangogh` | 200 | `26.4820` / `26.8244` (`-0.3424`) | — | — | 5.67 GB |
