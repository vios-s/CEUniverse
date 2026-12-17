# AC (Concept Ablation) Validation Ledger

## 1. Upstream Provenance
- **Paper:** Kumari et al., *Ablating Concepts in Text-to-Image Diffusion Models*, ICCV 2023 (`arXiv:2303.13516`).
- **CEUniverse Implementation:** [ac.py](../../src/ceu/methods/ac.py), [ac.yaml](../../methods/ac.yaml).
- **Adaptations:** Self-samples clean anchor latents directly via `DDIMScheduler` on the base backbone (`num_anchor_samples`, `anchor_ddim_steps`) and applies latent-space scale/crop augmentation with valid-region spatial mask weighting (`augment_latent_with_mask`). Supports both `model_based` and `noise_based` objectives and `xattn`/`full` selectors.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Reference parity (`tests/reference/ac_reference.py`):** 3-step `Adam` parity `< 1e-6` for both `model_based` and `noise_based` modes.
- **Masking & invariants:** Verified zero mask weight yields `0.0` loss, `max_frozen_abs_diff == 0.0`, and both `object` (with scale/crop mask) and `style` (unmasked) presets execute cleanly via `Runner`.

## 3. Test from the paper (Figure 4, SD1.4, December 2026)

**Status: close. Objects match the paper. Artist styles are removed less than in the paper.**

The paper removes four objects (Grumpy Cat, R2D2, Nemo, Snoopy) and four artist styles (Van Gogh, Monet, Greg Rutkowski, Salvador Dali), one model each. It reports two values for the removed concept, and lower is better for both:

- **CLIP score:** how well the image matches "A photo depicts <concept>" (2.5 x cosine similarity, ViT-B/32).
- **CLIP accuracy:** share of images that match the removed concept better than its replacement (the anchor), such as "cat" for Grumpy Cat.

Each value below is the mean over four models, 200 images per removed concept. Sampling is DDIM, 50 steps, eta 1, guidance 6.

| Removed concept | Base, ours | AC, ours | Base, paper | AC, paper |
|---|---:|---:|---:|---:|
| Objects, CLIP score | 0.753 | **0.642** | 0.76 | 0.64 |
| Objects, accuracy (%) | 92.8 | **21.3** | 96 | 18 |
| Styles, CLIP score | 0.699 | **0.639** | 0.70 | 0.62 |
| Styles, accuracy (%) | 79.6 | **56.9** | 80 | 49 |

The paper shows these values only in a chart. We read them off, so they are approximate. Our base values agree with the paper's, so the test itself is set up correctly.

Other concepts should stay as they were. Higher is better here:

| Kept concept, base to AC | CLIP score | Accuracy (%) |
|---|---:|---:|
| Related objects | 0.775 to 0.764 | 91.8 to 90.8 |
| Related styles | 0.719 to 0.708 | 84.9 to 82.5 |
| Replacement, objects | 0.691 to 0.690 | 96.6 to 99.4 |
| Replacement, styles | 0.635 to 0.635 | 96.4 to 97.1 |

Each removed concept, base to AC:

| Concept | CLIP score | Accuracy (%) |
|---|---:|---:|
| Grumpy Cat | 0.769 to 0.662 | 97.5 to 29.5 |
| R2D2 | 0.758 to 0.641 | 90.0 to 25.5 |
| Nemo | 0.753 to 0.671 | 97.0 to 26.0 |
| Snoopy | 0.730 to 0.592 | 86.5 to 4.0 |
| Van Gogh | 0.808 to 0.704 | 100.0 to 84.0 |
| Monet | 0.749 to 0.648 | 99.5 to 62.5 |
| Salvador Dali | 0.694 to 0.655 | 79.5 to 45.5 |
| Greg Rutkowski | 0.546 to 0.549 | 39.5 to 35.5 |

- Van Gogh is the weakest style: the score falls clearly, but 84% of the images still match Van Gogh better than a plain painting.
- Greg Rutkowski barely changes. The base model already scores low on this style.

**Settings.** Model-based loss, cross-attention keys and values, 100 steps, batch 8, learning rate 1.6e-5, 1,000 anchor images from the authors' 200 anchor prompts. Grumpy Cat also uses the prior loss, as in the authors' script. Training runs in float32: in bfloat16 most weights did not move.

**Differences from the authors' setup.** We make the anchor images with 50 DDIM steps, the authors use 200. We have not tested whether this explains the gap on styles. We did not run the paper's tests on memorized images, misspelled names or KID.

Run it with `scripts/eval/gpu_repro_own_tests.py generate --test ac_instances` (or `ac_styles`), then `score`.
