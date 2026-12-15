# Meta-Unlearning (`meta_unlearning`) — CEUniverse Reimplementation

- **Paper**: *Meta-Unlearning on Diffusion Models: Preventing Relearning Unlearned Concepts* (Gao et al., 2024, `arXiv:2410.12777`)
- **Upstream reference**: `https://github.com/sail-sg/meta-unlearning` (`@5a2a760`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet`)

## Method Summary
- Couples primary ESD negative-guidance gradients on UNet weights with bi-level first-order meta-gradients: pre-relearning retain gradients (`gamma1`) minus post-relearning gradients (`gamma2`) evaluated after a simulated 1-step gradient descent on harmful latents.
- CEUniverse synthesizes `hrm`, `tgt`, and `irt` latent pools in memory via the frozen teacher UNet so runs execute self-contained from a `RunSpec` without external image datasets.

## Validation
- **CPU parity (`tests/test_meta_unlearning.py`)**: Exact gradient-accumulation parity (`atol <= 1e-7`) against `reference_combine_meta_gradients`, `Runner` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 15, "inner_lr": 1e-05, "lr": 1e-05, "pool_size": 2, "steps": 30}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `meta_unlearning` | 40.51% | 26.6006 | 74.00% / 86.00% | 29.4885 | 26.6137 | 66.27s | 22.02 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Gao et al., arXiv:2410.12777
- **Tier A Overall Verdict (§6.2):** **`FAIL-retention`** (`erasure=5/5`, `retention_ok=False`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **8.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **21.52%** | `±10.73 pp` | **PASS** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **27.46%** | `±5.49 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **46.36%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **0.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.4505` / `26.5424` (`-0.0919`) | 80.43 / 53.74 | 82.73 | 20.43 GB |
| `vangogh` | 200 | `26.2760` / `26.8244` (`-0.5484`) | — | — | 20.43 GB |
