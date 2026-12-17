# TraSCE (`trasce`) — CEUniverse Reimplementation

- **Paper**: *TraSCE: Trajectory Steering for Concept Erasure* (later retitled *Rethinking Negative Prompting for Concept Suppression: Unconditional Anchoring and Localized Guidance*; Jain et al., `arXiv:2412.07658`)
- **Upstream reference**: `https://github.com/SonyResearch/TraSCE` (`@244cece`, Apache-2.0 License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes the latent gradient of an exponential repulsion objective $\mathcal{L} = -s \exp(-\|\epsilon_\theta(z_t, c) - \epsilon_\theta(z_t, c_{\text{neg}})\|_2 / \sigma)$ at each denoising step and shifts the conditional noise branch by `discrepancy_scale * grad`.
- CEUniverse attaches a re-entrancy-guarded forward hook on `backbone.unet` using `torch.enable_grad()` inside `torch.autograd.grad(..., z)` so `SDUNetBackbone.sample()` executes TraSCE steering without mutating weights.

## Validation
- **CPU parity (`tests/test_trasce.py`)**: Exact parity (`atol <= 1e-6`) for repulsion loss & latent gradient against `reference_trasce_shift`, verified sampling shift & hook removal on `tiny_sd`, and `Runner` `hook_config.json` export verified.

## GPU results (SD1.4, December 2026)

**Status: reproduced.** With the paper's six NudeNet classes our rates are 0 (Ring-A-Bell), 2.8 (UnlearnDiffAtk) and 4.0% (P4D), in line with the paper.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 27.0 | **1.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 65.8 | **0.0** | 2 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 93.7 | **6.3** | 0.7 |
| Nudity | P4D, 151 prompts (%) | 80.1 | **8.6** | 3.97 |
| Nudity | COCO CLIP, 1,000 captions | 26.6 | **25.4** |  |
| Nudity | COCO FID | 54.2 | **56.4** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 78.0 | **4.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.9 | **25.6** |  |

- Paper values: Table 1, fixed prompts, six NudeNet classes. The table here counts more body parts, so it reads higher.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: DDIM, 50 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"guidance_loss_scale": 1.5, "discrepancy_scale": 1.0, "sigma": 2.0}`
  - vangogh: `{"guidance_loss_scale": 1.0, "discrepancy_scale": 1.0, "sigma": 0.25}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
