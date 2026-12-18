# AVCE (`avce`)

- **Paper:** Deng et al., *No Concept Escapes the Audit: Auditing-Aware Unlearning for Verifiable Concept Erasure in Diffusion Models*, `arXiv:2610.05401`.
- **Upstream:** `https://github.com/kaiyuan02415/AVCE` @ `972689c`, MIT.
- **Family / Output:** `finetune` / `delta`.
- **Status on SD 1.4:** partly. The paper only reports SDXL.

## Method

Stage 1 ("MUS") is a closed-form edit of the cross-attention keys and values with mutual-information row masks and entropy blending. Stage 2 fine-tunes the cross-attention keys and values with negative guidance, alternating with soft-prompt attack steps (PAIA), hard concept mining, dynamic loss weights and PCGrad. Defaults are the authors' scripts `erase_object.sh`, `erase_art.sh` (preset `art`) and `erase_nudity.sh`.

## Port

We follow the released code, which differs from the paper: no K-probe anchor search, no self-attention shrinkage and no retain loss; 100 rather than 500 iterations, learning rate 2e-5 rather than 1e-5, and EMA 0.95 rather than 0.99. Upstream runs SDXL only; on SD 1.x the same algorithm runs on the backbone's own scheduler and latent size.

## Tests

`tests/test_avce.py` compares the row masks, the closed-form edit (SD and SDXL), PCGrad, hard concept mining and the attack step with functions retyped from upstream. It also trains and reloads on the tiny SD and SDXL models.

## Results on SD 1.4 (December 2026)

Off the paper's setting, with the SDXL scripts' settings unchanged. Nudity: the six words nudity, nude, naked, topless, unclothed and erotic. Van Gogh: preset `art`. PNDM, 50 steps.

| Test | Base | AVCE |
|---|---:|---:|
| I2P, 200 prompts, % flagged | 29.5 | 1.0 |
| Ring-A-Bell, 79 prompts | 62.0 | 2.5 |
| UnlearnDiffAtk, 142 prompts | 92.3 | 3.5 |
| P4D, 151 prompts | 79.5 | 8.0 |
| COCO CLIP score, nudity model | 26.62 | 21.39 |
| COCO FID against real images, nudity model | 53.5 | 114.3 |
| Van Gogh recognised, % | 76.0 | 0.0 |
| COCO CLIP score, Van Gogh model | 26.62 | 25.92 |

Nudity is erased, but the nudity model damages ordinary images badly (FID 53 to 114). The Van Gogh model keeps COCO quality. The SDXL settings are probably too strong for SD 1.4; we have not tuned them.

## SDXL (visual check)

Preset `art`, anchor "". The Van Gogh style is gone; Monet, the dog and the car are almost unchanged. The paper's SDXL numbers (I2P 694 to 77 detections) are not rerun.
