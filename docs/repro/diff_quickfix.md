# Diff-QuickFix (Causal-Localized Text-Encoder Closed-Form Edit)

- **Method ID:** `diff_quickfix`
- **Paper:** Basu et al., *"Localizing and Editing Knowledge in Text-to-Image Generative Models"*, ICLR 2024 (`arXiv:2310.13730`).
- **Family / Output:** `closed_form` / `delta` solving float64 normal equations on CLIP `text_encoder.encoder.layers.{self_layer}.self_attn.out_proj` while preserving `UNet` weights identically (`0.0` UNet change).
- **Upstream Fixes:** Accounted for `out_proj.bias` subtraction prior to closed-form solve, removed hardcoded `49407` / `77` CLIP tokens, handled bare `CLIPTextModel` without `.text_model`, and guaranteed forward hook removal in `finally`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_diff_quickfix.py` (float64 solver `< 1e-7` vs ref with bias, `edited.safetensors` load/roundtrip, zero UNet diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## Test from the paper (SD1.4, December 2026)

**Status: objects reproduced, artist styles erased less than in the paper.**

The paper removes objects and artist styles and reports the CLIP score between the images and the removed concept. We use the same concepts, 200 images per concept, DDIM with 50 steps, eta 1 and guidance 6 (the settings of the Concept Ablation evaluation). The table gives the mean over 4 objects (Grumpy Cat, R2D2, Nemo, Snoopy) and 4 artists (Van Gogh, Monet, Greg Rutkowski, Salvador Dali). Lower is better for the removed concept.

| CLIP score | Base, ours | Edited, ours | Drop, ours | Base to edited, paper | Drop, paper |
|---|---:|---:|---:|---:|---:|
| Removed objects | 30.1 | **24.4** | 5.7 | 28.2 to 22.1 | 6.1 |
| Removed artists | 28.0 | **24.4** | 3.6 | 27.9 to 22.0 | 5.9 |
| Other objects | 31.0 | 30.3 | 0.7 | | |
| Other artists | 28.8 | 28.6 | 0.2 | | |

- The paper shows these values only in a chart. We read them off, so they are approximate.
- The paper does not name its CLIP model. We use ViT-B/32, so compare the drops rather than the absolute scores.
- Share of images that CLIP still matches to the removed concept instead of its replacement: objects 93% to 4%, artists 80% to 32%.
- R2D2 is the weak spot for side effects. Related concepts fall from 85% to 68% on the same measure. For the other three objects they stay within 1 to 2 points or improve.

Run it with `scripts/eval/gpu_repro_own_tests.py generate --test ac_instances` (or `ac_styles`) and then `score`. The prompts and the score are those of the Concept Ablation paper.

## Difference from the released code

The authors' notebook puts the layer bias into the edit target, and the layer then adds the bias again. We subtract it, so it counts once, as in the paper's equation. Without the double bias both versions give the same weights (difference about 1e-9). As released, the weights differ by about 9% of their norm.
