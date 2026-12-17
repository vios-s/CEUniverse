# AEGIS (Adversarial Target-Guided Retention-Data-Free Robust Concept Erasure)

- **Method ID:** `aegis`
- **Paper:** Li et al., *"AEGIS: Adversarial Target-Guided Retention-Data-Free Robust Concept Erasure from Diffusion Models"*, ICLR 2026 (`arXiv:2602.06771`).
- **Family / Output:** `finetune` / `delta` (soft-prompt attack + Dynamic Gradient Regularization projecting conflicting gradients orthogonally away from base parameter drift without external retain data).
- **Ported / Clean-Room Source:** Clean-room port of `AEGIS/train-scripts/AEGIS.py` (CC-BY-4.0) from CompVis `ldm` to `diffusers` `SDUNetBackbone`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_aegis.py` (multi-step GP DGR gradient projection `< 1e-6` parity vs reference, soft-prompt attack + DGR Runner check, frozen guard) | Pass |
| Real-weight checkpoint audit | No local AEGIS checkpoint present | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: close.** P4D agrees with the paper. Ring-A-Bell and UnlearnDiffAtk stay a few points higher, and CLIP falls by 2.3.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **4.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **10.1** | 3.52 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **12.7** | 8.45 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **13.9** | 12.06 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **24.2** |  |
| Nudity | COCO FID | 53.7 | **55.2** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **2.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **24.6** |  |

- Paper values: UnlearnDiffAtk and P4D in the paper optimise their prompts against each edited model. We use fixed prompts, which is an easier test, so a lower rate here does not mean a better result.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"selector": "full", "iterations": 1000, "lr": 1e-05, "mu": 0.1, "attack_method": "fast_at", "adv_prompt_num": 1, "attack_steps": 1, "attack_lr": 0.001, "adv_prompt_update_step": 1, "warmup_iter": 0, "ddim_steps": 50, "start_guidance": 3.0, "rollout_cfg": true}`
  - vangogh: `{"selector": "full", "iterations": 1000, "lr": 1e-05, "mu": 0.1, "attack_method": "fast_at", "adv_prompt_num": 1, "attack_steps": 1, "attack_lr": 0.001, "adv_prompt_update_step": 1, "warmup_iter": 0, "ddim_steps": 50, "start_guidance": 3.0, "rollout_cfg": true}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
