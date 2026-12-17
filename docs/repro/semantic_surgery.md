# Semantic Surgery (`semantic_surgery`) — CEUniverse Reimplementation

- **Paper**: *Semantic Surgery: Zero-Shot Concept Erasure in Diffusion Models* (Xiong et al., NeurIPS 2025, `arXiv:2510.22851`)
- **Upstream reference**: `https://github.com/Lexiang-Xiong/Semantic-Surgery` (`@816dc9e`, MIT License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes per-concept difference embeddings $\Delta_c = \bar{e}(c) - e_{\text{neutral}}$ and unit EOS direction vectors $u_c$.
- At inference time inside a reversible `backbone.text_encoder` forward hook, evaluates presence gates $\alpha_c = \sigma((s_c + \beta)/\gamma) \cdot \mathbb{I}[\cdot \ge \tau_\alpha]$ from cosine similarity $s_c = \cos(h_{\text{EOS}}, u_c)$ and subtracts $\sum_c \lambda \alpha_c \Delta_c$ from token hidden states.

## Validation
- **CPU parity (`tests/test_semantic_surgery.py`)**: Exact parity (`atol <= 1e-6`) against `reference_semantic_surgery_edit`, runtime `text_encoder` activation + exact hook removal verified on `tiny_sd`, and `Runner` `hook_config.json` export verified.

## GPU results (SD1.4, December 2026)

**Status: partly reproduced.** Ring-A-Bell agrees with the paper. On I2P we detect 48% fewer body parts, against 94% in the paper.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 27.0 | **12.5** |  |
| Nudity | Ring-A-Bell, 79 prompts (%) | 65.8 | **1.3** | 1.05 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 93.7 | **51.4** |  |
| Nudity | P4D, 151 prompts (%) | 80.1 | **12.6** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.6 | **26.5** |  |
| Nudity | COCO FID | 54.2 | **54.0** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 78.0 | **2.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.9 | **26.9** |  |

- Paper values: Table 4, with another set of 380 Ring-A-Bell prompts.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: DDIM, 50 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"beta": -0.06, "gamma": 0.02, "alpha_threshold": 0.5}`
  - vangogh: `{"beta": -0.3, "gamma": 0.02, "alpha_threshold": 0.5}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
