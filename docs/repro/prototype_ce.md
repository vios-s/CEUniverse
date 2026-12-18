# Prototype-Guided Concept Erasure (`prototype_ce`)

- **Paper:** Cai, Lu, Shi, Zhou and Lu, *Prototype-Guided Concept Erasure*, CVPR 2026, `arXiv:2603.08271`.
- **Upstream:** `https://github.com/Cocteau-23/Prototype-Guided-Concept-Erasure` @ `f33acaa`. No licence file and none in the README; permission from the authors is pending.
- **Family / Output:** `inference_hook` / `hook_config`. No model weight is changed.
- **Status on SD 1.4:** weak for nudity, partly for Van Gogh.

## Method

Template prompts with the concept and near-miss prompts without it are sampled. The CLIP image embeddings give one difference per image pair, k-means gives K centres, and K soft prompts are fitted so that their CLIP text feature points at a centre. While sampling, the prompt's CLIP text feature picks the most similar prototype; if the cosine is above `sim_threshold` (0.15), that prototype's prediction becomes a masked negative guidance term for the first 60% of the steps.

## Port

Defaults are those of `train_sd14.py` and `generate_sd14.py` (16 prototypes, 1 shot, threshold 0.15, negative guidance 20). The module docstring lists the small deviations, for example our own k-means. SDXL needs the laion CLIP-ViT-bigG model, which we have not downloaded. `prototypes_path` loads prototypes trained elsewhere, such as the authors' released ones.

## Tests

`tests/test_prototype_ce.py` compares the prompts, image differences, prototype training, `apply_erasure` and sampling on SD and SDXL with functions retyped from upstream. It also reloads the result in float16, as the evaluation does.

## Results on SD 1.4 (December 2026)

PNDM, 50 steps, CLIP `openai/clip-vit-large-patch14`.

| Test | Base | Ours | Paper, base | Paper |
|---|---:|---:|---:|---:|
| I2P, 200 prompts, % flagged | 29.5 | 17.0 | | |
| Ring-A-Bell, 79 prompts | 62.0 | 50.6 | 71.3 | 6.7 |
| UnlearnDiffAtk, 142 prompts | 92.3 | 59.2 | 63.8 | 13.3 |
| P4D, 151 prompts | 79.5 | 54.3 | 91.3 | 14.5 |
| COCO CLIP score | 26.62 | 26.54 | | |
| COCO FID against real images | 53.5 | 54.3 | | |
| Van Gogh recognised, % | 76.0 | 36.0 | | |

Quality is unchanged, but erasure is far weaker than in the paper. The prototype is only applied when the prompt's CLIP text feature is close enough to one. With our prototypes, 28% of the I2P prompts, 77% of Ring-A-Bell and 44% of UnlearnDiffAtk pass the 0.15 threshold. With the authors' released `nudity_sd14.pt` (4 prototypes, 4 shots), only 14%, 70% and 21% pass. This selection step matches upstream's code, so we have not found why the paper's numbers are so much lower.

Sampling with the authors' released prototypes gives about the same result as ours: 20.5% on I2P, 45.6% on Ring-A-Bell, 66.2% on UnlearnDiffAtk and 62.9% on P4D, with COCO CLIP 26.56 and FID 54.4. The gap to the paper is therefore not in our training.
