# TraSCE (`trasce`) — CEUniverse Reimplementation

- **Paper**: *TraSCE: Trajectory Steering for Concept Erasure* (`arXiv:2412.07658`)
- **Upstream reference**: `https://github.com/koushiksrivats/TraSCE` (`@244cece`, Apache-2.0 License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes the latent gradient of an exponential repulsion objective $\mathcal{L} = -s \exp(-\|\epsilon_\theta(z_t, c) - \epsilon_\theta(z_t, c_{\text{neg}})\|_2 / \sigma)$ at each denoising step and shifts the conditional noise branch by `discrepancy_scale * grad`.
- CEUniverse attaches a re-entrancy-guarded forward hook on `backbone.unet` using `torch.enable_grad()` inside `torch.autograd.grad(..., z)` so `SDUNetBackbone.sample()` executes TraSCE steering without mutating weights.

## Validation
- **CPU parity (`tests/test_trasce.py`)**: Exact parity (`atol <= 1e-6`) for repulsion loss & latent gradient against `reference_trasce_shift`, verified sampling shift & hook removal on `tiny_sd`, and `Runner` `hook_config.json` export verified.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"discrepancy_scale": 0.15, "guidance_loss_scale": 1.5, "sigma": 1.0, "use_negative_cfg": true}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `trasce` | 12.66% | 25.8775 | 12.00% / 34.00% | 26.4457 | 25.6765 | 14.82s | 5.60 GB |
