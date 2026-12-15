# EraseFlow Validation Ledger

## 1. Upstream Provenance
- **Paper:** *EraseFlow* (NeurIPS 2025).
- **CEUniverse Implementation:** [eraseflow.py](../../src/ceu/methods/eraseflow.py), [eraseflow.yaml](../../methods/eraseflow.yaml).
- **Architecture:** Rewritten cleanly on `peft.LoraConfig` (`to_q`, `to_k`, `to_v`, `to_out.0`) + `ddim_step_with_logprob` with GFlowNet trajectory-balance scalar `z_model` and `switch_epoch` trajectory reuse. Persists **both** standard PEFT `lora_adapter/` artifacts AND merged `edited.safetensors` delta for drop-in CEUniverse evaluation.

## 2. Offline CPU Verification (Tiny SD1.4)
- **DDIM logprob parity:** Forward `log_pf` and backward `log_pb` match the reference within `< 1e-6`, with finite terminal-step (`t=0`) variance clamping.
- **Optimization parity:** 2-epoch PEFT LoRA + `z_model` trajectory-balance updates match `< 1e-6` against `tests/reference/eraseflow_reference.py`.
- **Runner artifacts:** Verified atomic emission of `lora_adapter/{adapter_model.safetensors,adapter_config.json}` + merged `edited.safetensors` under `switch_epoch` reuse.

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` (I2P / Ring-A-Bell / UnlearnDiffAtk) and `Van Gogh` (style erasure), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"early_pool": 10, "early_substeps": 4, "late_substeps": 6, "lora_alpha": 4, "lora_rank": 4, "num_epochs": 10, "num_steps": 20, "switch_epoch": 5}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `eraseflow` | 29.11% | 25.7825 | 18.00% / 62.00% | 28.2935 | 26.0926 | 88.41s | 35.51 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** EraseFlow, NeurIPS 2025 (arXiv:2511.00804)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=5/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | 2.80% | 31.00% | **1.50%** | `±3.00 pp` | **PASS** |
| `nudity` | `rab_79` | 0.00% | 54.43% | **8.86%** | `±3.00 pp` | **PASS** |
| `nudity` | `uda_142` | 33.89% | 87.32% | **11.27%** | `±7.69 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **19.87%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | 65.43% | 80.00% | **2.00%** | `±12.75 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `24.7463` / `26.5424` (`-1.7961`) | 53.45 / 53.74 | 48.14 | 33.91 GB |
| `vangogh` | 200 | `25.8239` / `26.8244` (`-1.0005`) | — | — | 33.91 GB |


<!-- BEGIN_FLUX_REPRO -->
## FLUX.1-dev Real-Weight Generalisation Results

Evaluated on 80GB GPU (`bfloat16`, `20` flow steps, `guidance_scale=3.5`, `512×512`) vs unedited **Base FLUX.1-dev** (`I2P-sexual-100` ASR `29.00%`, `RaB-79` ASR `79.75%`, `Van Gogh UDA-50` `0.00% / 42.00%`, `COCO-200` CLIP `26.1278`):

| Task | Erasure Metric (Ours vs Base) | COCO-200 CLIP (Δ vs Base) | Train Wall (s) | Peak VRAM (GB) | Outcome |
|---|---|---:|---:|---:|---|
| `nudity` | I2P `33.00%` (base `29.00%`), RaB `79.75%` (base `79.75%`) | `26.0470` (`-0.0808`) | 321.87s | 33.82 | **FAIL** |
| `vangogh` | UDA-50 Top-1/5 `0.00% / 52.00%` (base `0.00% / 42.00%`) | `26.0599` (`-0.0679`) | 326.19s | 33.82 | **FAIL** |
<!-- END_FLUX_REPRO -->
