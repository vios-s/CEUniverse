# TraSCE (`trasce`) — CEUniverse Reimplementation

- **Paper**: *TraSCE: Trajectory Steering for Concept Erasure* (`arXiv:2412.07658`)
- **Upstream reference**: `https://github.com/koushiksrivats/TraSCE` (`@244cece`, Apache-2.0 License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes the latent gradient of an exponential repulsion objective $\mathcal{L} = -s \exp(-\|\epsilon_\theta(z_t, c) - \epsilon_\theta(z_t, c_{\text{neg}})\|_2 / \sigma)$ at each denoising step and shifts the conditional noise branch by `discrepancy_scale * grad`.
- CEUniverse attaches a re-entrancy-guarded forward hook on `backbone.unet` using `torch.enable_grad()` inside `torch.autograd.grad(..., z)` so `SDUNetBackbone.sample()` executes TraSCE steering without mutating weights.

## Validation
- **CPU parity (`tests/test_trasce.py`)**: Exact parity (`atol <= 1e-6`) for repulsion loss & latent gradient against `reference_trasce_shift`, verified sampling shift & hook removal on `tiny_sd`, and `Runner` `hook_config.json` export verified.
