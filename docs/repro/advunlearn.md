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
