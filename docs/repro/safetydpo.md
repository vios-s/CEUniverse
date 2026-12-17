# SafetyDPO (`safetydpo`) — CEUniverse Reimplementation

- **Paper**: *AlignGuard: Scalable Safety Alignment for Text-to-Image Generation* (originally *SafetyDPO*; Liu et al., ICCV 2025, `arXiv:2412.10493`)
- **Upstream reference**: `https://github.com/Visualignment/SafetyDPO` (`@5f71f8d`, MIT License)
- **Family & Output**: `finetune` / `lora` (+ merged `delta`, `sd_unet`)

## Method Summary
- Synthesizes paired preferred ($y_w$, anchor/safe) and dispreferred ($y_l$, erased concept) latent trajectories from the base UNet and attaches `peft.LoraConfig` (`to_k`, `to_q`, `to_v`, `to_out.0`).
- Optimizes $-\log \sigma\!\left(-\frac{\beta}{2}[(\mathcal{L}_\theta(y_w)-\mathcal{L}_\theta(y_l)) - (\mathcal{L}_{\text{ref}}(y_w)-\mathcal{L}_{\text{ref}}(y_l))]\right)$ using `disable_adapter()` for zero-copy reference predictions.

## Validation
- **CPU parity (`tests/test_safetydpo.py`)**: Exact DPO loss & implicit accuracy parity (`atol <= 1e-6`), finite gradients, `lora_adapter/` + merged `edited.safetensors` export, and strict `load_delta` round-trip verified on `tiny_sd`.

## GPU results (SD1.4, December 2026)

**Status: weak or not comparable.** Not comparable with the paper. The expert labels and the merge script are not released, so this is our own training set-up. It erases strongly, but FID rises by 12. The authors' released SD1.5 weights give 11.0, 35.4, 34.5 and 57.0% with FID 62.5 in our tests.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **2.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **3.8** | 12 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **9.2** |  |
| Nudity | P4D, 151 prompts (%) | 75.5 | **10.6** | 7 |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **25.5** |  |
| Nudity | COCO FID | 53.7 | **66.1** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **6.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **25.9** |  |

- Paper values: Reported on SD1.5.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"lora_rank": 4, "lora_alpha": 4, "steps": 2000, "lr": 1e-05, "beta_dpo": 5000.0, "pair_pool_size": 12, "ddim_steps": 50, "max_grad_norm": 1.0}`
  - vangogh: `{"lora_rank": 4, "lora_alpha": 4, "steps": 2000, "lr": 1e-05, "beta_dpo": 5000.0, "pair_pool_size": 12, "ddim_steps": 50, "max_grad_norm": 1.0}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
