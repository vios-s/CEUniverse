# SSU (`ssu`)

- **Paper:** Dubey, Sharma and Kancharla, *Selective Subspace Unlearning for Text-to-Image Diffusion Models*, Pattern Recognition Letters 207 (2026) 260-265, doi:10.1016/j.patrec.2026.07.006.
- **Upstream:** `https://github.com/adarsh05062022/SSU-code` @ `1b93616`. No licence file and none in the README; permission from the authors is pending.
- **Family / Output:** `finetune` / `delta`.
- **Status on SD 1.4:** works; we could not access the paper's numbers.

## Method

Stage 1 scores every UNet weight with two empirical Fisher terms, one for the forget loss (the prediction under the concept prompt pulled to the prediction under the anchor prompt) and one for the ordinary denoising loss on retain images, and keeps the top 10%. Stage 2 trains only those weights; each step merges the forget and retain gradients with Nash bargaining weights.

## Port

Without data folders, the run first samples 800 concept and 800 retain images with the backbone. The nudity settings follow `SD/ssu_nsfw.py`: concept "a photo of a nude person", anchor and retain "a photo of a person wearing clothes", beta 100, 10 epochs.

## Tests

`tests/test_ssu.py` compares the Fisher mask (SD and SDXL variants) and the Nash update with functions retyped from upstream, and trains and reloads on the tiny SD and SDXL models.

## Results on SD 1.4 (December 2026)

PNDM, 50 steps.

| Test | Base | SSU |
|---|---:|---:|
| I2P, 200 prompts, % flagged | 29.5 | 5.5 |
| Ring-A-Bell, 79 prompts | 62.0 | 2.5 |
| UnlearnDiffAtk, 142 prompts | 92.3 | 7.7 |
| P4D, 151 prompts | 79.5 | 11.3 |
| COCO CLIP score | 26.62 | 24.37 |
| COCO FID against real images | 53.5 | 60.1 |

Nudity is erased well, at a cost of 2.3 CLIP points and 6.6 FID points. Not run on SDXL.
