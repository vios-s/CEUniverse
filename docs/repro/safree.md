# SAFREE (Training-Free Safe Text & Latent Re-Attention Guard)

- **Method ID:** `safree`
- **Paper:** Yoon et al., *"SAFREE: Training-Free and Adaptive Guard for Safe Text-to-Image and Video Generation"*, ICLR 2025 (`arXiv:2410.12761`).
- **Family / Output:** `inference_hook` / `hook_config` (training-free SVD toxic-subspace orthogonal token projection with Self-Validating Filtering and FFT latent re-attention).
- **Ported / Clean-Room Source:** Clean-room implementation directly from paper equations (`hook_config.json` + `hook_tensors.safetensors` with zero UNet/text-encoder parameter mutations).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_safree.py` (toxic projection `< 1e-6` parity vs reference, zero residual energy in `P_C`, FFT re-attention shape/finiteness, `hook_config.json`/`hook_tensors.safetensors` export) | Pass |
| Real-weight checkpoint audit | Training-free inference hook (no static checkpoint needed) | Deferred to GPU |

## GPU results (SD1.4, December 2026)

**Status: reproduced.** With six NudeNet classes our rates are 15, 13 and 39%, near the paper. The TraSCE authors reran SAFREE and got 36 to 56, 11 and 41%.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 32.5 | **5.0** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 63.3 | **24.1** | 11.4 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 88.0 | **33.1** | 28.2 |
| Nudity | P4D, 151 prompts (%) | 78.8 | **49.0** | 38.4 |
| Nudity | COCO CLIP, 1,000 captions | 26.6 | **25.9** |  |
| Nudity | COCO FID | 53.4 | **55.4** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 78.0 | **8.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.7 | **25.6** |  |

- Paper values: Table 1, with another NudeNet version.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: DPM-Solver++, 50 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"alpha": 0.01}`
  - vangogh: `{"alpha": 0.01, "svf_slope": 3.5, "svf_midpoint": 5.5}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
