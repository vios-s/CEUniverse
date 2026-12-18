# LECO (`leco`)

- **Paper:** none. LECO is a community project: `https://github.com/p1atdev/LECO` @ `a93cb46`, Apache-2.0.
- **Family / Output:** `gated_adapter` / `lora`.
- **Status on SD 1.4:** works; there are no published numbers to compare with.

## Method

A LoRA (rank 4, alpha 1) on every Linear and Conv2d layer inside the UNet's transformer blocks is trained with an ESD-style target: its prediction for the concept is pulled to `eps(neutral) - guidance_scale * (eps(concept) - eps(unconditional))`, on latents from a partial DDIM rollout of the LoRA model itself. Defaults are `examples/config.yaml` and `examples/prompts.yaml`: 500 steps, learning rate 1e-4, batch 2, 512 px. Upstream's `train_lora_xl.py` reads the same settings for SDXL.

## Tests

`tests/test_leco.py` compares the loss with upstream's, and three training steps with upstream's loop (same seed, LoRA initialisation and random draws give the same UNet). It also trains and reloads on the tiny SD and SDXL models.

## Results on SD 1.4 (December 2026)

Van Gogh, anchor "", PNDM, 50 steps.

| Test | Base | LECO |
|---|---:|---:|
| Van Gogh recognised, % | 76.0 | 2.0 |
| COCO CLIP score | 26.62 | 25.82 |
| COCO FID against real images | 53.5 | 54.1 |

## SDXL (visual check)

Defaults, anchor "". The Van Gogh style is only slightly weaker; the other prompts barely change. Upstream gives no SDXL settings, so we did not tune them.
