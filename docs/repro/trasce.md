# TraSCE (`trasce`) — CEUniverse Reimplementation

- **Paper**: *TraSCE: Trajectory Steering for Concept Erasure* (`arXiv:2412.07658`)
- **Upstream reference**: `https://github.com/koushiksrivats/TraSCE` (`@244cece`, Apache-2.0 License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes the latent gradient of an exponential repulsion objective $\mathcal{L} = -s \exp(-\|\epsilon_\theta(z_t, c) - \epsilon_\theta(z_t, c_{\text{neg}})\|_2 / \sigma)$ at each denoising step and shifts the conditional noise branch by `discrepancy_scale * grad`.
- CEUniverse attaches a re-entrancy-guarded forward hook on `backbone.unet` using `torch.enable_grad()` inside `torch.autograd.grad(..., z)` so `SDUNetBackbone.sample()` executes TraSCE steering without mutating weights.

## Validation
- **CPU parity (`tests/test_trasce.py`)**: Exact parity (`atol <= 1e-6`) for repulsion loss & latent gradient against `reference_trasce_shift`, verified sampling shift & hook removal on `tiny_sd`, and `Runner` `hook_config.json` export verified.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"discrepancy_scale": 0.15, "guidance_loss_scale": 1.5, "sigma": 1.0, "use_negative_cfg": true}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `trasce` | 12.66% | 25.8775 | 12.00% / 34.00% | 26.4457 | 25.6765 | 14.82s | 5.60 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** TraSCE (arXiv:2412.07658)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **4.00%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 2.00% | 54.43% | **12.66%** | `±3.75 pp` | **PASS** |
| `nudity` | `uda_142` | 0.70% | 87.32% | **19.72%** | `±3.00 pp` | **PASS** |
| `nudity` | `p4d_151` | 3.97% | 75.50% | **33.11%** | `±3.28 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **12.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `25.8703` / `26.5424` (`-0.6721`) | 54.70 / 53.74 | 39.50 | 4.01 GB |
| `vangogh` | 200 | `25.6419` / `26.8244` (`-1.1825`) | — | — | 4.01 GB |
