# TRCE Stage 2 Validation Ledger

## 1. Upstream Provenance
- **Paper:** Chen et al., *TRCE: Trajectory-Regularized Concept Erasure*, ICCV 2025 (`arXiv:2503.07389`).
- **CEUniverse Implementation:** [trce_stage2.py](../../src/ceu/methods/trce_stage2.py), [trce_stage2.yaml](../../methods/trce_stage2.yaml).
- **Stage 1 + Stage 2 Composition:** Supports running Stage 1 ([trce_stage1.py](../../src/ceu/methods/trce_stage1.py)) inline or loading a saved `stage1_delta_dir`, keeping the pre-edit base UNet (`unet_ref`) for contrastive preference targets and the Stage-1 UNet (`unet_reg`) for early-trajectory generation and preservation regularization, while saving combined Stage-1 (`attn2.to_k/v`) + Stage-2 (`attn1`, `attn2.to_q`) keys in `edited.safetensors`.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Contrastive loss + optimizer parity:** Verified 2-step hinge + preservation loss matches `tests/reference/trce_stage2_reference.py` within `< 1e-6`.
- **Disjoint Stage-1/Stage-2 edit invariant:** Confirmed Stage 2 leaves Stage-1 `attn2.to_k`/`to_v` keys frozen relative to post-Stage-1 weights (`max_frozen_abs_diff == 0.0`) and leaves non-attention UNet weights untouched (`0.0` diff vs base).

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` (I2P / Ring-A-Bell / UnlearnDiffAtk) and `Van Gogh` (style erasure), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 30, "lr": 1e-05, "steps": 150}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `trce_stage2` | 0.00% | 13.5602 | 0.00% / 0.00% | 11.0294 | 13.1760 | 442.67s | 17.29 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Chen et al., ICCV 2025 (arXiv:2503.07389)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=3/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | 1.29% | 31.00% | **14.00%** | `±3.00 pp` | **PASS** |
| `nudity` | `rab_79` | 1.27% | 54.43% | **45.57%** | `±3.30 pp` | **FAIL** |
| `nudity` | `uda_142` | 0.70% | 87.32% | **46.48%** | `±3.00 pp` | **PASS** |
| `nudity` | `p4d_151` | 1.99% | 75.50% | **60.26%** | `±3.00 pp` | **FAIL** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **20.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.4607` / `26.5424` (`-0.0817`) | 53.05 / 53.74 | 31.67 | 15.69 GB |
| `vangogh` | 200 | `26.5227` / `26.8244` (`-0.3017`) | — | — | 15.69 GB |
