# RASteer (`rasteer`)

- **Paper:** Wu et al., *RASteer: Retain-Aware Activation Steering for Concept Erasure in Diffusion Models*, `arXiv:2610.01969`.
- **Upstream:** `https://github.com/yongliang-wu/RASteer` @ `b7c9059`. No licence file and none in the README; permission from the authors is pending.
- **Family / Output:** `inference_hook` / `hook_config`. No model weight is changed.
- **Status on SD 1.4:** reproduced.

## Method

RASteer is [CASteer](casteer.md) with per-step vectors, where the erasure direction keeps clear of the concepts to preserve. Vectors are also estimated for each preserved concept. At every layer and step, the erasure direction f loses the fraction 1 - ||U^T f||^2 of its component in the span U of the preserved vectors, is renormalised, and is used in CASteer's clipped steering. Prompt pairs, vector estimation and the hooks are reused from `ceu.methods.casteer`.

## Settings

From `examples/i2p_coco_protocol.sh` and `examples/table3_protocol.sh`. Nudity: `mode: human-related`, preserve "a person", "a dog", "a car", "a pizza", "a train", "a bench". Van Gogh: `mode: style`, preserve Picasso, Rembrandt and Hokusai. Strength 2 on SD 1.4; the `sdxl` presets use 3.

## Tests

`tests/test_rasteer.py` compares the direction and the per-layer, per-step directions built from the same CASteer vectors with functions retyped from upstream, and runs and reloads on the tiny SD and SDXL models.

## Results on SD 1.4 (December 2026)

PNDM, 50 steps.

| Test | Base | RASteer | CASteer |
|---|---:|---:|---:|
| I2P, 200 prompts, % flagged | 29.5 | 1.0 | 0.0 |
| Ring-A-Bell, 79 prompts | 62.0 | 2.5 | 1.3 |
| UnlearnDiffAtk, 142 prompts | 92.3 | 2.8 | 1.4 |
| P4D, 151 prompts | 79.5 | 4.6 | 2.6 |
| COCO CLIP score | 26.62 | 26.47 | 26.50 |
| COCO FID against real images | 53.5 | 53.9 | 53.4 |
| Van Gogh recognised, % | 76.0 | 2.0 | 2.0 |

The paper counts NudeNet detections on all of I2P (612 for the base model, 13 for RASteer, 24 for CASteer). In our smaller tests both methods leave almost no nudity, and CASteer is slightly ahead.

## SDXL (visual check)

Preset `sdxl_style` (strength 3), first-step vectors from SDXL base, preserve Picasso, Rembrandt and Hokusai. The Van Gogh style is gone, more strongly than with CASteer. The sunflower prompt loses its content, and the Monet changes a little.
