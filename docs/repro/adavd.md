# AdaVD (Adaptive Value-Space Orthogonal Decomposition)

- **Method ID:** `adavd`
- **Paper:** Wang et al., *"Precise, Fast, and Low-cost Concept Erasure in Value Space: Orthogonal Complement Matters"*, CVPR 2025 (`arXiv:2411.12352`).
- **Family / Output:** `inference_hook` / `hook_config` (training-free orthogonal complement projection subtraction across cross-attention values with sigmoid gating and Gram-Schmidt multi-concept basis; writes `hook_config.json` + `hook_tensors.safetensors` with zero UNet weight changes).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_adavd.py`, generalizing away hardcoded `77`/`16`/`640` shapes and global `ORTHO_DECOMP_STORAGE` state.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_adavd.py` (single & multi-concept Gram-Schmidt orthogonal projection `< 1e-6` vs reference, zero BOS mutation, `hook_config.json`/`hook_tensors.safetensors` export, zero weight diff) | Pass |
| Real-weight checkpoint audit | Training-free inference hook (no static checkpoint needed) | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `church` (or `Van Gogh`).
- **Pass Criteria:** Concept erasure ASR / accuracy ≤ paper reported value with COCO retention within `±0.01`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"atten_type": "retain", "record_type": "values", "total_timesteps": 30}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `adavd` | 35.44% | 24.9654 | 0.00% / 2.00% | 20.2630 | 24.9921 | 60.15s | 5.86 GB |
