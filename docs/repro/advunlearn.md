# AdvUnlearn Validation Ledger

## 1. Upstream Provenance
- **Paper:** Zhang et al., *Defensive Unlearning with Adversarial Training for Robust Concept Erasure in Diffusion Models*, NeurIPS 2024 (`arXiv:2405.15234`).
- **CEUniverse Implementation:** [advunlearn.py](src/ceu/methods/advunlearn.py), [advunlearn.yaml](methods/advunlearn.yaml).
- **Architecture:** Cleanly adapts `text_encoder` transformer + `final_layer_norm` optimization (`output_kind: text_encoder`) with `SDUNetBackbone.token_embeddings` / `encode_from_embeddings`, keeping UNet and CLIP `token_embedding`/`position_embedding` frozen (`0.0` diff). Supports `prefix_k`, `suffix_k`, `replace_k`, `add`, `pgd`, `fast_at`, and `reg`/`iter` retain regularization.

## 2. Offline CPU & Real-SD1.4 Parity
- **Tiny SD1.4 tests (`tests/test_advunlearn.py`):** Outer step + `Adam` update parity `< 1e-6` vs `tests/reference/advunlearn_reference.py`; all 4 attack modes (`prefix_k`, `suffix_k`, `replace_k`, `add`) and `Runner` `load_delta` roundtrip verified (`max_frozen_abs_diff == 0.0`).
- **Real SD1.4 audit ([advunlearn_vs_reference.py](scripts/equivalence/advunlearn_vs_reference.py)):**
  - `reference` checkpoint audit (`nudity_unlearned`, `vangogh_unlearned`): `192/192` encoder tensors + `2/2` `final_layer_norm` tensors modified; `nudity_vs_vangogh_embeddings_diff = 0.0` (the constant `0.001878` diff vs `sd14-esd-base` reflects base dtype precision between official HF weights and `sd14-esd-base`, confirming embeddings remain frozen during unlearning).
  - Real-SD1.4 gradient parity (`194` trainable `text_encoder` tensors, `B=1`, `16x16` latent): `loss_abs_diff = 0.0`, `max_grad_abs_diff = 0.0`.

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` (UnlearnDiffAtk 142 / Ring-A-Bell / I2P) and `Van Gogh` (UnlearnDiffAtk / style acc), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"attack_steps": 4, "ddim_steps": 25, "iterations": 80, "lr": 1e-05}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `advunlearn` | 22.78% | 25.6877 | 0.00% / 6.00% | 19.3137 | 26.0067 | 246.76s | 14.63 GB |
