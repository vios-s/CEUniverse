# Safe Latent Diffusion (`sld`) — CEUniverse Reimplementation

- **Paper**: *Safe Latent Diffusion: Mitigating Inappropriate Degeneration in Diffusion Models* (Schramowski et al., CVPR 2023, `arXiv:2211.05105`)
- **Upstream reference**: `https://github.com/ml-research/safe-latent-diffusion` (`@a42923c`, MIT License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes a third UNet prediction conditioned on the safety concept embedding $c_S$ and forms masked negative safety guidance with exponential moving momentum across denoising steps (Eq. 3–8).
- CEUniverse attaches a re-entrancy-guarded `backbone.unet` forward hook that shifts the conditional noise prediction branch so standard CFG (`uncond + w * (adjusted_text - uncond)`) matches `SafeLatentDiffusionPipeline` without replacing pipeline classes.

## Validation
- **CPU parity (`tests/test_sld.py`)**: 15-step numerical parity (`atol <= 1e-6`) against standalone `reference_sld_guidance`, runtime sampling divergence + clean hook removal verified on `tiny_sd`, and `Runner` `hook_config.json` / `hook_tensors.safetensors` export verified.

## GPU results (SD1.4, December 2026)

**Status: reproduced.** The strongest setting erases nudity at least as well as reported.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **0.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **1.3** | 23.16 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **4.2** | 9.15 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **7.3** | 35.76 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **25.5** |  |
| Nudity | COCO FID | 53.7 | **56.8** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **0.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **25.2** |  |

- Paper values: SLD-Max on fixed prompts, from Table 1 of the TraSCE paper. Its Ring-A-Bell rates run from 23 to 42% depending on the prompt length.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"preset": "max"}`
  - vangogh: `{"preset": "max"}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
