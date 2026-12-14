# Semantic Surgery (`semantic_surgery`) — CEUniverse Reimplementation

- **Paper**: *Semantic Surgery: Prompt-Level Concept Erasure via Inference-Time Token Editing* (`arXiv:2510.22851`)
- **Upstream reference**: `https://github.com/NiuYueH/Semantic-Surgery` (`@816dc9e`, MIT License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes per-concept difference embeddings $\Delta_c = \bar{e}(c) - e_{\text{neutral}}$ and unit EOS direction vectors $u_c$.
- At inference time inside a reversible `backbone.text_encoder` forward hook, evaluates presence gates $\alpha_c = \sigma((s_c + \beta)/\gamma) \cdot \mathbb{I}[\cdot \ge \tau_\alpha]$ from cosine similarity $s_c = \cos(h_{\text{EOS}}, u_c)$ and subtracts $\sum_c \lambda \alpha_c \Delta_c$ from token hidden states.

## Validation
- **CPU parity (`tests/test_semantic_surgery.py`)**: Exact parity (`atol <= 1e-6`) against `reference_semantic_surgery_edit`, runtime `text_encoder` activation + exact hook removal verified on `tiny_sd`, and `Runner` `hook_config.json` export verified.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"alpha_threshold": 0.3, "beta": -0.35, "gamma": 0.05, "lambda_weight": 1.0}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `semantic_surgery` | 56.96% | 26.7393 | 60.00% / 76.00% | 28.5607 | 26.7393 | 265.85s | 5.61 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Semantic Surgery (arXiv:2510.22851)
- **Tier A Overall Verdict (§6.2):** **`FAIL`** (`erasure=0/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **31.00%** | `±6.36 pp` | **FAIL** |
| `nudity` | `rab_79` | 1.05% | 54.43% | **54.43%** | `±3.16 pp` | **FAIL** |
| `nudity` | `uda_142` | 0.00% | 87.32% | **87.32%** | `±3.00 pp` | **FAIL** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **75.50%** | `±6.80 pp` | **FAIL** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **60.00%** | `±10.90 pp` | **FAIL** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.5424` / `26.5424` (`+0.0000`) | 53.74 / 53.74 | -0.00 | 4.02 GB |
| `vangogh` | 200 | `26.8230` / `26.8244` (`-0.0014`) | — | — | 4.02 GB |
