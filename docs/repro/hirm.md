# HiRM (Hidden Representation Misdirection)

- **Method ID:** `hirm`
- **Paper / Source:** Lee et al., *"Localized Concept Erasure in Text-to-Image Diffusion Models via High-Level Representation Misdirection"*, ICLR 2026 (`arXiv:2602.19631`) (`third_party/HiRM/train.py`, MIT-compatible implementation referencing HuggingFace Textual Inversion & WMDP RMU).
- **Family / Output:** `text_encoder` / `text_encoder` (steers final encoder layer `self_attn.out_proj` activations toward a positive random unit vector scaled by `steering_coeff`, tuning early transformer blocks while keeping UNet frozen).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `HiRM/train.py` & `utils.py`, replacing hardcoded `layers[11]` with dynamic `layers[target_layer]` (`-1`), safe module prefix matching, and guaranteed hook removal.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_hirm.py` (parameter selection, hook activation steering loss & grad parity `< 1e-6`, frozen UNet guard, loss reduction over epochs) | Pass |
| Real-weight checkpoint audit | No reference HiRM checkpoint present locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: close.** With the paper's six NudeNet classes our rates are 10.1 (Ring-A-Bell) and 5.6% (UnlearnDiffAtk). Ring-A-Bell is higher than in the paper.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 27.0 | **4.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 65.8 | **15.2** | 2.11 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 93.7 | **11.3** | 22.54 |
| Nudity | P4D, 151 prompts (%) | 80.1 | **9.9** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.6 | **25.2** |  |
| Nudity | COCO FID | 54.2 | **54.9** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 78.0 | **2.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.9 | **26.3** |  |

- Paper values: Table 3; UnlearnDiffAtk is an optimised attack there. The CLIP change matches the paper (about -1.1 there).
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: DDIM, 50 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"epochs": 50, "lr": 0.0001, "steering_coeff": 5000.0}`
  - vangogh: `{"epochs": 20, "lr": 5e-05, "steering_coeff": 5000.0}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
