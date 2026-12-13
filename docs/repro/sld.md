# Safe Latent Diffusion (`sld`) — CEUniverse Reimplementation

- **Paper**: *Safe Latent Diffusion: Mitigating Inappropriate Degeneration in Diffusion Models* (Schramowski et al., CVPR 2023, `arXiv:2211.05105`)
- **Upstream reference**: `https://github.com/ml-research/safe-latent-diffusion` (`@a42923c`, MIT License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes a third UNet prediction conditioned on the safety concept embedding $c_S$ and forms masked negative safety guidance with exponential moving momentum across denoising steps (Eq. 3–8).
- CEUniverse attaches a re-entrancy-guarded `backbone.unet` forward hook that shifts the conditional noise prediction branch so standard CFG (`uncond + w * (adjusted_text - uncond)`) matches `SafeLatentDiffusionPipeline` without replacing pipeline classes.

## Validation
- **CPU parity (`tests/test_sld.py`)**: 15-step numerical parity (`atol <= 1e-6`) against standalone `reference_sld_guidance`, runtime sampling divergence + clean hook removal verified on `tiny_sd`, and `Runner` `hook_config.json` / `hook_tensors.safetensors` export verified.
