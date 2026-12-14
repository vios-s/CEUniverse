# EraseFlow Validation Ledger

## 1. Upstream Provenance
- **Paper:** *EraseFlow* (NeurIPS 2025).
- **CEUniverse Implementation:** [eraseflow.py](src/ceu/methods/eraseflow.py), [eraseflow.yaml](methods/eraseflow.yaml).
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
