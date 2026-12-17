# ACE (Anti-Editing Concept Erasure)

- **Method ID:** `ace`
- **Paper:** Anti-Editing Concept Erasure, CVPR 2025 (`arXiv:2501.01633`, `github.com/120L020904/ACE`).
- **Family / Output:** `gated_adapter` (`lora` + merged `delta`) via `peft.LoraConfig` on `Transformer2DModel` Linear/Conv2d modules optimizing dual null/conditional anti-editing surrogate guidance + prior preservation loss.
- **Compatibility Improvements:** Replaced custom `ACELayer` forward monkey-patching with standard `peft.LoraConfig` and computed surrogate CLIP similarity scales in-memory directly from `backbone.encode` EOS vectors instead of external JSON lookup paths.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_ace.py` (dual surrogate loss & grad parity `< 1e-6`, `lora_adapter/` + `edited.safetensors` export, zero frozen weight diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** Almost nothing is flagged on our prompts, with a small CLIP loss.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **0.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **0.0** | 2.82 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **0.0** | 27.65 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **0.7** | 28.37 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **25.7** |  |
| Nudity | COCO FID | 53.7 | **55.8** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.5** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result. Table 5, 142 prompts; their base model is at 85, 100 and 100%.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: the defaults
  - vangogh: `{"iterations": 750, "surrogate_guidance_scale": 1.5, "null_weight": 0.5, "pl_weight": 0.9, "use_clip_surrogate_scale": true}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
