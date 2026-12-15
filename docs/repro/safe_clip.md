# Safe-CLIP (`safe_clip`) — CEUniverse Reimplementation

- **Paper**: *Safe-CLIP: Removing NSFW Concepts from Vision-and-Language Models* (Poppi et al., ECCV 2024, `arXiv:2311.16254`)
- **Upstream reference**: `https://github.com/aimagelab/safe-clip` (`@a638c0a`, no LICENSE file)
- **Family & Output**: `text_encoder` (`sd_unet`)

## Method Summary
- Attaches PEFT LoRA (`k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`) to CLIP `text_encoder` and optimizes Safe-CLIP's 4 text-modality objectives: cosine redirection + contrastive InfoNCE redirection (`CLIPLoss_Positive`) toward safe anchor representations, paired with cosine + InfoNCE preservation relative to the frozen base encoder.
- Merges LoRA adapters via `merge_and_unload()` so standard `SDUNetBackbone.load_delta` restores edited `text_encoder` weights seamlessly.

## Validation
- **CPU parity (`tests/test_safe_clip.py`)**: Exact cosine + InfoNCE objective parity (`atol <= 1e-6`), finite gradients, `text_encoder` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"iterations": 200, "lora_rank": 8, "lr": 0.0001}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `safe_clip` | 45.57% | 26.0972 | 24.00% / 60.00% | 27.9523 | 26.1508 | 56.49s | 6.05 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Poppi et al., ECCV 2024 (arXiv:2311.16254)
- **Tier A Overall Verdict (§6.2):** **`FAIL-retention`** (`erasure=4/5`, `retention_ok=False`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **24.00%** | `±6.36 pp` | **FAIL** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **7.59%** | `±10.73 pp` | **PASS** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **23.24%** | `±5.49 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **1.32%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **2.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `22.7340` / `26.5424` (`-3.8084`) | 56.56 / 53.74 | 61.56 | 4.91 GB |
| `vangogh` | 200 | `26.0343` / `26.8244` (`-0.7901`) | — | — | 4.47 GB |
