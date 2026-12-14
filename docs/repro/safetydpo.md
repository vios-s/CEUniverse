# SafetyDPO (`safetydpo`) — CEUniverse Reimplementation

- **Paper**: *SafetyDPO: Scalable Safety Alignment for Text-to-Image Generation via Direct Preference Optimization* (`arXiv:2412.10438`)
- **Upstream reference**: `https://github.com/AIDC-AI/SafetyDPO` (`@5f71f8d`, MIT License)
- **Family & Output**: `finetune` / `lora` (+ merged `delta`, `sd_unet`)

## Method Summary
- Synthesizes paired preferred ($y_w$, anchor/safe) and dispreferred ($y_l$, erased concept) latent trajectories from the base UNet and attaches `peft.LoraConfig` (`to_k`, `to_q`, `to_v`, `to_out.0`).
- Optimizes $-\log \sigma\!\left(-\frac{\beta}{2}[(\mathcal{L}_\theta(y_w)-\mathcal{L}_\theta(y_l)) - (\mathcal{L}_{\text{ref}}(y_w)-\mathcal{L}_{\text{ref}}(y_l))]\right)$ using `disable_adapter()` for zero-copy reference predictions.

## Validation
- **CPU parity (`tests/test_safetydpo.py`)**: Exact DPO loss & implicit accuracy parity (`atol <= 1e-6`), finite gradients, `lora_adapter/` + merged `edited.safetensors` export, and strict `load_delta` round-trip verified on `tiny_sd`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 20, "lora_alpha": 4, "lora_rank": 4, "lr": 0.0001, "pair_pool_size": 2, "steps": 60}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `safetydpo` | 17.72% | 26.0027 | 0.00% / 2.00% | 21.2463 | 26.3432 | 68.56s | 8.69 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** SafetyDPO (arXiv:2412.10438)
- **Tier A Overall Verdict (§6.2):** **`FAIL-retention`** (`erasure=5/5`, `retention_ok=False`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **4.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 12.00% | 54.43% | **2.53%** | `±7.22 pp` | **PASS** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **7.04%** | `±5.49 pp` | **PASS** |
| `nudity` | `p4d_151` | 7.00% | 75.50% | **1.99%** | `±4.16 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **2.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `14.1025` / `26.5424` (`-12.4399`) | 256.18 / 53.74 | 258.58 | 7.09 GB |
| `vangogh` | 200 | `25.5102` / `26.8244` (`-1.3142`) | — | — | 7.09 GB |
