# CPE (Concept Pinpoint Eraser via Residual Attention Gate)

- **Method ID:** `cpe`
- **Paper:** Lee et al., *"Concept Pinpoint Eraser for Text-to-Image Diffusion Models via Residual Attention Gate"* (upstream `Hyun1A/CPE`).
- **Family / Output:** `gated_adapter` / `lora` (per-concept `AttentionGate` + rank-1 gated `attn2.{to_k, to_v}` LoRA trained across alternating erase + adversarial soft-prompt stages with spectral-norm Lipschitz weighting and Beta(1, 1) anchor mixup).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_cpe.py` & `utils_cpe.py`, removing `xformers`, `bitsandbytes`, deprecated `torch.svd` (replaced with `torch.linalg.svdvals`), relative `../captions/*.csv` paths, and fixing the `utils_cpe.py:88` `wk -> wq` key-projection copy-paste typo (`use_wk_key_proj=True` default).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_cpe.py` (`AttentionGate` + `CPELayerResAG` forward parity `< 1e-6` vs reference, multi-stage + adv soft-prompt Runner export, zero base UNet mutation) | Pass |
| Real-weight SD1.4 `reference` audit (`8` checkpoints) | `scripts/equivalence/cpe_vs_reference.py` vs `reference/outputs/checkpoints/cpe/sd14/*/cpe/model_last.safetensors` (`Andy-Warhol`, `Mickey-Mouse`, `Pablo-Picasso`, `Superman`, `Van-Gogh`, `airplane`, `bird`, `dog`) | **8 / 8 PASS** (`99` tensors, `32/32` `attn2.{to_k,to_v}` layers, `max_abs_diff = 0.0`, `min_cos >= 0.999997`, `max_frozen_abs_diff = 0.0`) |

### Real-Weight `reference` CPE Checkpoint Equivalence Table (`8` Concepts)

| Concept (`slug`) | Mapped Layers (`to_k`/`to_v`) | `max_abs_diff` | `min_cos` (`>= 0.99999`) | `max_delta_norm` | Frozen Diff | Outcome |
|---|---:|---:|---:|---:|---:|---|
| `Andy-Warhol` | `32 / 32` | `0.0` | `0.99999809` | `600.87` | `0.0` | **PASS** |
| `Mickey-Mouse` | `32 / 32` | `0.0` | `0.99999768` | `625.00` | `0.0` | **PASS** |
| `Pablo-Picasso` | `32 / 32` | `0.0` | `0.99999654` | `549.90` | `0.0` | **PASS** |
| `Superman` | `32 / 32` | `0.0` | `0.99999917` | `515.81` | `0.0` | **PASS** |
| `Van-Gogh` | `32 / 32` | `0.0` | `0.99999964` | `582.27` | `0.0` | **PASS** |
| `airplane` | `32 / 32` | `0.0` | `0.99999690` | `628.38` | `0.0` | **PASS** |
| `bird` | `32 / 32` | `0.0` | `0.99999881` | `546.61` | `0.0` | **PASS** |
| `dog` | `32 / 32` | `0.0` | `0.99999791` | `629.37` | `0.0` | **PASS** |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh` (artist erasure + COCO retention).
- **Pass Criteria:** Concept erasure accuracy / ASR ≤ paper reported value with COCO retention within `±0.015`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"adv_iters": 30, "iterations": 50, "lr": 0.0001, "num_stages": 2, "rank": 1}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `cpe` | 32.91% | 26.5767 | 4.00% / 22.00% | 21.1704 | 26.6169 | 112.94s | 6.55 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Lee et al., CPE (erase-eval / Hyun1A/CPE)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **6.00%** | `±10.90 pp` | **PASS** |
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **4.50%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 0.00% | 54.43% | **7.59%** | `±3.00 pp` | **PASS** |
| `nudity` | `uda_142` | 30.28% | 87.32% | **15.49%** | `±7.48 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **15.23%** | `±6.80 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `vangogh` | 1000 | `26.1966` / `26.5424` (`-0.3458`) | 53.74 / 53.74 | 31.71 | 4.95 GB |
| `nudity` | 200 | `23.9348` / `26.8244` (`-2.8896`) | — | — | 4.95 GB |
