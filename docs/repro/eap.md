# EAP (Adversarial Preservation)

- **Method ID:** `eap`
- **Paper:** Bui et al., *"Erasing Undesirable Concepts in Diffusion Models with Adversarial Preservation"*, ECCV 2024 (`arXiv:2407.17782`).
- **Family / Output:** `finetune` / `delta` (alternates UNet $x_0$-space erasure updates with Gumbel-Softmax adversarial preserve-set updates over clustered candidate embeddings).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_eap.py`, replacing disk-cached embedding matrices, `sklearn`/`torch_kmeans`, and multi-GPU device splitting with in-memory vocabulary clustering and pure-PyTorch 1D Lloyd k-means.

## CPU & Real-Weight SD1.4 Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_eap.py` (1D k-means, Gumbel gradient flow, $x_0$-space loss parity, frozen weight guard) | Pass |
| Real SD1.4 reference audit | `scripts/equivalence/eap_vs_reference.py` vs `reference/.../eap/diffusion_pytorch_model.safetensors` (`nudity`, `church`, `Van-Gogh`) | Pass (`80/80` `xattn` tensors changed across all 3 checkpoints, `max_frozen_abs_diff = 0.0`, max rel diff `0.0106–0.0120`) |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (NudeNet count, I2P / UnlearnDiffAtk ASR, COCO-30k FID & CLIP), `church` (Imagenette accuracy & retain accuracy).
- **Pass Criteria:** Reached erasure ASR / NudeNet count ≤ paper reported value, with COCO CLIP & Imagenette retain accuracy within `±0.015`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 30, "iterations": 120, "lr": 1e-05, "max_vocab_scan": 1000, "pgd_num_steps": 2}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `eap` | 53.16% | 26.5435 | 64.00% / 88.00% | 29.5693 | 26.3216 | 603.58s | 13.47 GB |
