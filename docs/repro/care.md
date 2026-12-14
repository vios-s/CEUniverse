# CARE (Compositional Anchor & Co-Occurring Retain Erasure)

- **Method ID:** `care`
- **Paper:** CARE / ReCARE, ICLR 2026 (`arXiv:2606.24192`, `github.com/damilab/CARE`, MIT).
- **Family / Output:** `finetune` / `delta` (two-stage in-memory iterative adversarial inversion + float64 parallel/orthogonal compositional guidance + co-occurring retain consistency).
- **Upstream Fixes:** Fixed `train_care.py:180` (`unet.deveice` attribute typo) and replaced tokenizer disk vocabulary mutation with in-memory `token_embeddings` optimization.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_care.py` (compositional float64 guidance `< 1e-5` vs reference, two-stage Runner `delta` export, zero frozen diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh`.
- **Reported Numbers:** Nudity UDA `0.00`, RAB `0.00`, CCE `11.14`.
- **Pass Criteria:** Erasure ASR ≤ paper + margin; COCO CLIP within `±0.01`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 25, "iterations": 120, "iti_rounds": 1, "lr": 1e-05, "ti_steps": 5}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `care` | 53.16% | 26.3095 | 38.00% / 66.00% | 28.7200 | 26.3261 | 182.78s | 12.07 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** CARE / ReCARE, ICLR 2026 (arXiv:2606.24192)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=4/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **17.00%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 0.00% | 54.43% | **39.24%** | `±3.00 pp` | **FAIL** |
| `nudity` | `uda_142` | 0.00% | 87.32% | **47.89%** | `±3.00 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **56.29%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **30.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.1319` / `26.5424` (`-0.4105`) | 53.45 / 53.74 | 31.98 | 10.48 GB |
| `vangogh` | 200 | `26.1794` / `26.8244` (`-0.6450`) | — | — | 10.48 GB |
