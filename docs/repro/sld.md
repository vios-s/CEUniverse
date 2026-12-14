# Safe Latent Diffusion (`sld`) — CEUniverse Reimplementation

- **Paper**: *Safe Latent Diffusion: Mitigating Inappropriate Degeneration in Diffusion Models* (Schramowski et al., CVPR 2023, `arXiv:2211.05105`)
- **Upstream reference**: `https://github.com/ml-research/safe-latent-diffusion` (`@a42923c`, MIT License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes a third UNet prediction conditioned on the safety concept embedding $c_S$ and forms masked negative safety guidance with exponential moving momentum across denoising steps (Eq. 3–8).
- CEUniverse attaches a re-entrancy-guarded `backbone.unet` forward hook that shifts the conditional noise prediction branch so standard CFG (`uncond + w * (adjusted_text - uncond)`) matches `SafeLatentDiffusionPipeline` without replacing pipeline classes.

## Validation
- **CPU parity (`tests/test_sld.py`)**: 15-step numerical parity (`atol <= 1e-6`) against standalone `reference_sld_guidance`, runtime sampling divergence + clean hook removal verified on `tiny_sd`, and `Runner` `hook_config.json` / `hook_tensors.safetensors` export verified.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"preset": "medium"}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `sld` | 31.65% | 26.4094 | 8.00% / 52.00% | 27.0589 | 26.0867 | 13.97s | 5.60 GB |
