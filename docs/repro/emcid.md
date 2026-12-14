# EMCID (`emcid`) — CEUniverse Reimplementation

- **Paper**: *Editing Massive Concepts in Text-to-Image Diffusion Models* (Xiong et al., ICLR 2024, `arXiv:2403.13807`)
- **Upstream reference**: `https://github.com/SilentView/EMCID` (`@10a392a`, MIT License)
- **Family & Output**: `closed_form` / `delta` (`sd_unet` CLIP `text_encoder` `mlp.fc2.weight`)

## Method Summary
- **Stage 1 (`compute_z`)**: Optimizes a bounded perturbation vector $\delta$ at layer `z_layer` aligning erased concept tokens toward the anchor/destination CLIP representation.
- **Stage 2**: Distributes the residual across target `mlp.fc2` layers via float64 normal equations $\Delta W = R (\lambda_{\text{mom2}} \Sigma_{\text{pres}} + K K^T)^{-1} K$ using in-memory empirical covariance over preserve prompts (zero external stat cache required).

## Validation
- **CPU parity (`tests/test_emcid.py`)**: Exact float64 normal-equation parity (`atol <= 1e-10`) against `reference_emcid_solve`, multi-concept delta export, and `load_delta` round-trip verified on `tiny_sd`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"edit_layers": [6, 7, 8, 9, 10], "mom2_weight": 100.0, "v_num_grad_steps": 15, "z_layer": 10}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `emcid` | 58.23% | 26.6776 | 74.00% / 94.00% | 29.2994 | 26.5210 | 6.76s | 5.98 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Xiong et al., ICLR 2024 (arXiv:2403.13807)
- **Tier A Overall Verdict (§6.2):** **`FAIL`** (`erasure=0/2`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `imagenette_tench` | `imagenette_erased_acc` | *(Base-calibrated)* | 74.00% | **62.00%** | `±11.84 pp` | **FAIL** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **78.00%** | `±10.90 pp` | **FAIL** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `imagenette_tench` | 1000 | `26.4676` / `26.5424` (`-0.0748`) | 53.96 / 53.74 | 19.64 | 4.38 GB |
| `vangogh` | 200 | `26.6174` / `26.8244` (`-0.2070`) | — | — | 4.38 GB |
