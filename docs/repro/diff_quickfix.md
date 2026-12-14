# Diff-QuickFix (Causal-Localized Text-Encoder Closed-Form Edit)

- **Method ID:** `diff_quickfix`
- **Paper:** Basu et al., *"Localizing and Editing Knowledge in Text-to-Image Generative Models"*, ICLR 2024 (`arXiv:2310.13730`).
- **Family / Output:** `closed_form` / `delta` solving float64 normal equations on CLIP `text_encoder.encoder.layers.{self_layer}.self_attn.out_proj` while preserving `UNet` weights identically (`0.0` UNet change).
- **Upstream Fixes:** Accounted for `out_proj.bias` subtraction prior to closed-form solve, removed hardcoded `49407` / `77` CLIP tokens, handled bare `CLIPTextModel` without `.text_model`, and guaranteed forward hook removal in `finally`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_diff_quickfix.py` (float64 solver `< 1e-7` vs ref with bias, `edited.safetensors` load/roundtrip, zero UNet diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"lamb": 0.01, "self_layer": 0, "use_eos": true}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `diff_quickfix` | 45.57% | 26.8644 | 2.00% / 16.00% | 23.0821 | 26.0054 | 5.94s | 5.64 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Basu et al., ICLR 2024 (arXiv:2310.13730)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=2/2`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `imagenette_tench` | `imagenette_erased_acc` | *(Base-calibrated)* | 74.00% | **6.00%** | `±11.84 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **2.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `imagenette_tench` | 1000 | `26.1427` / `26.5424` (`-0.3997`) | 53.28 / 53.74 | 35.42 | 4.05 GB |
| `vangogh` | 200 | `25.9904` / `26.8244` (`-0.8340`) | — | — | 4.05 GB |
