# SepME (`sepme`) — CEUniverse Reimplementation

- **Paper**: *SepME: Separable, Recoverable, and Sustainable Multi-Concept Erasure in Diffusion Models* (Zhao et al., ACM CCS 2024, `arXiv:2402.05947`)
- **Upstream reference**: `https://github.com/Con6924/SepME` (`@8596d7d`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet` `attn2.{to_k,to_v}.weight`)

## Method Summary
- Computes float64 SVD nullspace basis $B_c$ orthogonal to unconditional, anchor, preserve, and co-occurring concept embeddings (replacing upstream's slow symbolic `sympy` nullspace).
- Optimizes separable increments $\Delta W_c = P_c B_c$ minimizing inner-product directional alignment $\langle \epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing),\; \epsilon_0(x_t, c) - \epsilon_0(x_t, \varnothing) \rangle + \beta \|\Delta W\|_1$ across cross-attention K/V projections.

## Validation
- **CPU parity (`tests/test_sepme.py`)**: Exact nullspace orthogonality (`< 1e-11` residual on retain vectors), loss parity (`atol <= 1e-6`), multi-concept `Runner` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 20, "iterations": 80, "lr": 2e-05, "stop_threshold": 0.0}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `sepme` | 45.57% | 26.6619 | 36.00% / 78.00% | 29.4896 | 26.7283 | 241.80s | 8.94 GB |
