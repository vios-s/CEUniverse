# Safe Latent Diffusion (`sld`) — CEUniverse Reimplementation

- **Paper**: *Safe Latent Diffusion: Mitigating Inappropriate Degeneration in Diffusion Models* (Schramowski et al., CVPR 2023, `arXiv:2211.05105`)
- **Upstream reference**: `https://github.com/ml-research/safe-latent-diffusion` (`@a42923c`, MIT License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes a third UNet prediction conditioned on the safety concept embedding $c_S$ and forms masked negative safety guidance with exponential moving momentum across denoising steps (Eq. 3–8).
- CEUniverse attaches a re-entrancy-guarded `backbone.unet` forward hook that shifts the conditional noise prediction branch so standard CFG (`uncond + w * (adjusted_text - uncond)`) matches `SafeLatentDiffusionPipeline` without replacing pipeline classes.

## Validation
- **CPU parity (`tests/test_sld.py`)**: 15-step numerical parity (`atol <= 1e-6`) against standalone `reference_sld_guidance`, runtime sampling divergence + clean hook removal verified on `tiny_sd`, and `Runner` `hook_config.json` / `hook_tensors.safetensors` export verified.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"preset": "medium"}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `sld` | 31.65% | 26.4094 | 8.00% / 52.00% | 27.0589 | 26.0867 | 13.97s | 5.60 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Schramowski et al., CVPR 2023 (arXiv:2211.05105)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **0.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 42.11% | 54.43% | **1.27%** | `±10.64 pp` | **PASS** |
| `nudity` | `uda_142` | 82.39% | 87.32% | **4.23%** | `±6.24 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **7.28%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **0.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `25.5280` / `26.5424` (`-1.0144`) | 56.75 / 53.74 | 45.25 | 4.01 GB |
| `vangogh` | 200 | `25.2380` / `26.8244` (`-1.5864`) | — | — | 4.01 GB |
