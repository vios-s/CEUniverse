# MCE (Minimalist Concept Erasure)

- **Method ID:** `mce`
- **Paper:** Zhang et al., *"Minimalist Concept Erasure in Generative Models"*, ICML 2025 (`arXiv:2507.13386`).
- **Family / Output:** `inference_hook` / `hook_config` (Hard-Concrete / Sigmoid forward-hook neuron masks over UNet FFN/output projections with global or local top-ratio binarization; keeps UNet weights frozen).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval-upstream/train_methods/mce_models/hooks/{base,linear_layer}.py` without requiring `cc3m` metadata TSVs.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_mce.py` (Hard-Concrete `[0, 1]` gate + gradient flow, global top-k binarization parity vs reference, `hook_config.json`/`hook_tensors.safetensors` export, zero weight diff) | Pass |
| Real-weight checkpoint audit | No local MCE checkpoint present | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (RAB / MMA / P4D), `Van Gogh`.
- **Pass Criteria:** Attack ASR ≤ paper reported baseline with COCO retention within `±0.02`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 20, "lr": 0.5, "steps": 40}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `mce` | 60.76% | 26.6824 | 78.00% / 90.00% | 28.6748 | 26.6399 | 83.59s | 8.58 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Zhang et al., ICML 2025 (arXiv:2507.13386)
- **Tier A Overall Verdict (§6.2):** **`FAIL`** (`erasure=0/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **27.00%** | `±6.36 pp` | **FAIL** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **56.96%** | `±10.73 pp` | **FAIL** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **78.17%** | `±5.49 pp` | **FAIL** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **77.48%** | `±6.80 pp` | **FAIL** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **78.00%** | `±10.90 pp` | **FAIL** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.4482` / `26.5424` (`-0.0942`) | 52.46 / 53.74 | 37.37 | 6.99 GB |
| `vangogh` | 200 | `26.6053` / `26.8244` (`-0.2191`) | — | — | 6.99 GB |
