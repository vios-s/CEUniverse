# TokenErase (Learned Eraser Token & MRSA Injection)

- **Method ID:** `tokenerase`
- **Paper:** TokenErase, CVPR 2026 Findings (`github.com/xszz666/TokenErase`).
- **Family / Output:** `inference_hook` / `hook_config` optimizing an in-memory slider-scaled eraser token embedding (`[0.0, 1.0, 2.0]`) alongside `einops` Multi-Reference Self-Attention (`MRSA`) injection and COCO invariance loss, attaching a reversible runtime `text_encoder` hook without mutating UNet or tokenizer vocabulary.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_tokenerase.py` (MRSA `einops` mix `< 1e-5` vs reference, slider loss parity `< 1e-6`, hook toggle roundtrip, zero weight diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 25, "default_inference_scale": 1.5, "enable_mrsa": false, "iterations": 60}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `tokenerase` | 55.70% | 26.7232 | 80.00% / 92.00% | 28.4323 | 26.7302 | 105.95s | 14.12 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** TokenErase, CVPR 2026 Findings
- **Tier A Overall Verdict (§6.2):** **`FAIL`** (`erasure=1/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **25.00%** | `±6.36 pp` | **FAIL** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **65.82%** | `±10.73 pp` | **FAIL** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **77.46%** | `±5.49 pp` | **FAIL** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **79.47%** | `±6.80 pp` | **FAIL** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **24.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.5355` / `26.5424` (`-0.0069`) | 53.12 / 53.74 | 27.68 | 20.36 GB |
| `vangogh` | 200 | `26.5857` / `26.8244` (`-0.2387`) | — | — | 20.35 GB |
