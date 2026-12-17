# AdvUnlearn Validation Ledger

## 1. Upstream Provenance
- **Paper:** Zhang et al., *Defensive Unlearning with Adversarial Training for Robust Concept Erasure in Diffusion Models*, NeurIPS 2024 (`arXiv:2405.15234`).
- **CEUniverse Implementation:** [advunlearn.py](../../src/ceu/methods/advunlearn.py), [advunlearn.yaml](../../methods/advunlearn.yaml).
- **Architecture:** Cleanly adapts `text_encoder` transformer + `final_layer_norm` optimization (`output_kind: text_encoder`) with `SDUNetBackbone.token_embeddings` / `encode_from_embeddings`, keeping UNet and CLIP `token_embedding`/`position_embedding` frozen (`0.0` diff). Supports `prefix_k`, `suffix_k`, `replace_k`, `add`, `pgd`, `fast_at`, and `reg`/`iter` retain regularization.

## 2. Offline CPU & Real-SD1.4 Parity
- **Tiny SD1.4 tests (`tests/test_advunlearn.py`):** Outer step + `Adam` update parity `< 1e-6` vs `tests/reference/advunlearn_reference.py`; all 4 attack modes (`prefix_k`, `suffix_k`, `replace_k`, `add`) and `Runner` `load_delta` roundtrip verified (`max_frozen_abs_diff == 0.0`).
- **Real SD1.4 audit ([advunlearn_vs_reference.py](../../scripts/equivalence/advunlearn_vs_reference.py)):**
  - reference checkpoint audit (`nudity_unlearned`, `vangogh_unlearned`): `192/192` encoder tensors + `2/2` `final_layer_norm` tensors modified; `nudity_vs_vangogh_embeddings_diff = 0.0` (the constant `0.001878` diff vs `sd14-esd-base` reflects base dtype precision between official HF weights and `sd14-esd-base`, confirming embeddings remain frozen during unlearning).
  - Real-SD1.4 gradient parity (`194` trainable `text_encoder` tensors, `B=1`, `16x16` latent): `loss_abs_diff = 0.0`, `max_grad_abs_diff = 0.0`.

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Erasure agrees with the authors' released weights, which give 1.0, 7.6, 6.3 and 0.7% on the four nudity tests with CLIP 23.9. Both lose about 3 CLIP points. Our Van Gogh model loses more quality than the released one (CLIP 23.3 against 26.2).

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **5.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **6.3** |  |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **8.4** | 28.87 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **1.3** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **23.6** |  |
| Nudity | COCO FID | 53.7 | **55.5** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** | 2 |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **23.3** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result. Table 4, the fast variant with 1 attack step, which is the one we run; the full one reports 21.13.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"attack_method": "fast_at", "attack_steps": 1}`
  - vangogh: `{"attack_method": "fast_at", "attack_steps": 1, "retain_loss_w": 0.5}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
