# SPM (One-dimensional Adapter / Semi-Permeable Membrane)

- **Method ID:** `spm`
- **Paper:** Lyu et al., *"One-dimensional Adapter to Rule Them All: Concepts, Diffusion Models and Erasing Applications"*, CVPR 2024 (`arXiv:2312.02051`).
- **Family / Output:** `gated_adapter` / `lora` (attaches rank-1 LoRA adapters to all `Linear` and `Conv2d` children inside `Transformer2DModel` blocks, exports `lora_adapter/` + merged `edited.safetensors`).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_spm.py` and `utils_spm.py`, using PyTorch `AdamW` + `peft.LoraConfig` (replacing `bitsandbytes.optim.AdamW8bit`, custom forward monkey-patching, and `torch.cuda.empty_cache()`).

## CPU & Real-Weight SD1.4 Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_spm.py` (target discovery, LA anchors, loss & grad parity vs `reference/spm_reference.py`, Runner LoRA + merged delta artifacts) | Pass |
| Real SD1.4 reference audit | `scripts/equivalence/spm_vs_reference.py` vs `reference/.../nudity_last.safetensors` | Pass (`192/192` modules, `rank=1, alpha=1.0`, PEFT vs merged fwd max diff `3.16e-6`, frozen `0.0`) |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (I2P / Ring-A-Bell / UnlearnDiffAtk ASR, NudeNet count, COCO-30k FID & CLIP), `Van Gogh` (style erasure / retention).
- **Pass Criteria:** Reached erasure ASR / NudeNet count ≤ paper reported value under identical prompts, with COCO-10k/30k CLIP retention within `±0.01`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"iterations": 450, "la_strength": 10.0, "lr": 0.0001, "lr_warmup_steps": 30, "max_denoising_steps": 30, "rank": 4}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `spm` | 36.71% | 26.4232 | 56.00% / 80.00% | 29.2547 | 26.6008 | 1260.92s | 23.79 GB |
