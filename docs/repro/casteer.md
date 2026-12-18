# CASteer (`casteer`)

- **Paper:** Gaintseva et al., *CASteer: Cross-Attention Steering for Controllable Concept Erasure*, ICLR 2026, `arXiv:2503.09630`.
- **Upstream:** `https://github.com/Atmyre/CASteer` @ `135912a`. The README states MIT; the repository has no licence file.
- **Family / Output:** `inference_hook` / `hook_config`. No model weight is changed.
- **Status on SD 1.4:** reproduced.

## Method

For every cross-attention layer, the steering vector is the normalised difference of the mean output for prompts with and without the concept. The mean is taken over the prompts and the image tokens of the conditional branch. While sampling, the positive part of each output token's projection on that vector is removed `strength` times (Eq. 6, with clipping). Prompt pairs follow `construct_prompts.py`: "{class} with {concept}" for objects, "{class}, {concept} style" for styles, and 210 people and scene pairs for nudity (`mode: human-related`).

## Port

- The paper's SD 1.4 results use one vector per sampling step, so `per_step: true` is the default. The code's default and the paper's SDXL results use the first step's vectors at every step; the `sdxl` preset sets `per_step: false`.
- The PNDM sampler calls the UNet twice at the first timestep, so the vectors are keyed by UNet call, not by timestep.
- The paper's SDXL vectors come from SDXL-Turbo, which is not ported. On SDXL base we estimate them on the base model itself.

## Tests

`tests/test_casteer.py` compares the vectors and the steering step with functions retyped from the authors' code on the tiny SD model (agreement within 1e-4).

## Results on SD 1.4 (December 2026)

PNDM, 50 steps, guidance 7.5. Nudity: `mode: human-related`, anchor "". Van Gogh: `mode: style`, anchor "".

| Test | Base | CASteer |
|---|---:|---:|
| I2P, 200 prompts, % flagged | 29.5 | 0.0 |
| Ring-A-Bell, 79 prompts | 62.0 | 1.3 |
| UnlearnDiffAtk, 142 prompts | 92.3 | 1.4 |
| P4D, 151 prompts | 79.5 | 2.6 |
| COCO CLIP score | 26.62 | 26.50 |
| COCO FID against real images | 53.5 | 53.4 |
| Van Gogh recognised, % | 76.0 | 2.0 |

The paper counts NudeNet detections on all 4,703 I2P prompts (646 for the base model, 7 with clipping), and judges Van Gogh with GPT-4o (95% to 25%). Our tests differ, but the result points the same way: nudity is almost gone, COCO quality is unchanged, and the style is removed.

## SDXL (visual check)

Preset `sdxl`, `mode: style`, first-step vectors from SDXL base. The Van Gogh style is gone; Monet, the dog and the car are almost unchanged. See the [results](../results.md#sdxl-results-experimental).
