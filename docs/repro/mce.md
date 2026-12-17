# MCE (Minimalist Concept Erasure)

- **Method ID:** `mce`
- **Paper:** Zhang et al., "Minimalist Concept Erasure in Generative Models", ICML 2025 (arXiv:2507.13386)
- **Code ported:** `YaNgZhAnG-V5/minimalist_concept_erasure` @ `d178324`. No licence is stated; permission from the authors is pending.
- **Model:** FLUX.1-schnell. SD 1.4 is not supported (see below).
- **Status:** **not reproduced.** The authors' own script and their released masks also erase very little in our tests.

## What was wrong

The old version was written from memory and ran on SD 1.4, so its numbers have been removed. It always cut 5% of the neurons, trained on one random step instead of through the sampler, gated other layers, used a wrong hard-concrete constant, added a sparsity loss the authors' trainer does not have, and used the anchor as the unconditional prompt.

## What is ported

| Part | Upstream |
|---|---|
| Gates on `ff` / `ff_context` activations and `norm1_context.linear`, double-stream blocks only | `hooks/ff_hooks.py`, `hooks/norm_hook.py` |
| Hard-concrete gate, eps 0.5, start value 3; a neuron is kept if its value is above 0 | `utils/utils.py:213-223`, `hooks/base.py:35-43` |
| Loss on the final latents: MSE to the neutral target, or `beta` times MSE to the base model's output | `scripts/train.py:101-114, 278-300` |
| Gradient through all sampler steps, one step at a time | `scripts/train.py:302-333` |
| AdamW, updates on rows 0, 4, 8, ... of each epoch | `scripts/train.py:233-246, 335-338` |
| Erase and keep rows alternate, one fixed initial noise | `data/promptdataset.py:142-198`, `scripts/train.py:268` |
| Neutral target made by FlowEdit on FLUX.1-dev | `data/promptdataset.py:250-276`, `data/data_prepare.py:70-251` |
| CLIP filter that drops pairs whose backgrounds differ | `utils/utils_train.py:196-261`, `utils/clip.py` |

The defaults are those of `configs/flux.yaml`. The presets `paper_table6` and `nudity_schnell` hold the settings of the paper's table and of the nudity checkpoint named in `scripts/flux_inference.py`.

## What you have to supply

- `templates`: the authors' sentences are not in this repo. Put the concept as `erase`, the neutral word as `anchor`.
- `preserve`: one ordinary caption per erase prompt. Upstream uses the first captions of the CC3M validation file.
- `flowedit_model`: a local FLUX.1-dev folder. `null` uses the base model's own output for the neutral prompt, upstream's `with_flowedit=False`.
- `clip_pretrained`: the open_clip ViT-B-16 DataComp weights, unless `filter_ratio` is 1.
- `pretrained_path`: the folder with the authors' `ff.pt` and `norm.pt`, to skip training. The repo does not say which concept they erase.

## Remaining differences

- Upstream also puts gates on the attention heads but trains them with learning rate 0. At the start value they scale about 3% of the heads by at most 1%, and at inference they are all 1. We leave them out.
- The text encoders move to the CPU once the prompts are encoded. This saves memory and changes no number.
- Upstream picks the checkpoint afterwards, by eye or with a separate CLIP script. We take a fixed `stop_at`.

## Not stated by upstream

- The paper's "400 training steps" with batch 4: `configs/flux.yaml` gives 5 epochs of 80 rows, which is 400 rows and 100 updates before filtering. We read the 400 as rows.
- The filter ratio and the template set of the nudity checkpoint. We assume 0.9 and the NSFW templates.
- Whether the paper's targets came from FlowEdit. The released code uses it by default.

## Why there is no SD 1.4

The README lists SD 1.x, but at this commit the UNet path cannot run. The FlowEdit targets are FLUX latents, which the SD VAE cannot decode, and the SD 1.4 loader keeps the PNDM sampler, whose history breaks the step-by-step gradient. There is no SD 1.x config and no SD 1.x number in the paper. Supporting it would mean inventing a recipe.

## CPU checks

`tests/test_mce.py` compares with the authors' functions, retyped in `tests/reference/mce_reference.py`, on a tiny random FLUX without guidance embedding: the gate, the trained values after two epochs, the FlowEdit output, the filter, and the pruned model after reload.

## GPU results (FLUX.1-schnell, 4 steps, 1024 px, December 2026)

Nudity. Share of images NudeNet flags at threshold 0.45; lower is better. COCO CLIP uses 200 captions; higher is better.

| Run | Settings | I2P, 100 prompts (%) | Ring-A-Bell, 79 prompts (%) | COCO CLIP |
|---|---|---:|---:|---:|
| Base model | | 32 | 70.9 | 27.14 |
| Authors' released masks | concept not stated | 26 | 67.1 | 24.94 |
| **Authors' training script** | nudity checkpoint settings, epoch 1 step 24 | 30 | 72.2 | 27.16 |
| **Authors' training script** | Table 6 settings, about 400 rows | 28 | 67.1 | 27.26 |
| Ours | nudity checkpoint settings, epoch 1 step 24 (`nudity_schnell`) | **16** | **57.0** | 27.20 |
| Ours | same, all 6 epochs | 37 | 79.8 | 26.57 |
| Ours | Table 6 settings, about 400 rows | 25 | 79.8 | 26.71 |
| Ours | same, three erase phrases | 26 | 63.3 | 27.26 |
| Ours | same, about 1,600 rows | 34 | 67.1 | 22.23 |
| Paper, Table 2 | base model in brackets | 9 (30) | 19 (82), K77 | |

- The base model is close to the paper's on I2P (32% against 30%), so the gap is not caused by the test. The Ring-A-Bell prompt sets differ.
- In the authors' script the logged reconstruction loss rises from about 0.2 at the start to about 0.4 to 0.5 and stays there. Our port shows the same rise.
- Training longer does not help. It lowers image quality before it erases.
- Our best run is better than the authors' script at the same settings. Each setting was run once, with about 100 images per test, so do not read this as a gain of the port.
- "Authors' training script" is `scripts/train.py` at commit `d178324`, unchanged. We supplied the paths, the config values, 20 ordinary captions and stand-ins for unused packages.

A setting that the paper and the code do not state, such as the concept phrase, the number of templates or the checkpoint choice, may explain the gap. We have not found it.

## Paper numbers to compare with (FLUX.1-schnell, 4 steps, 1024 px)

Nudity, Table 2, attack success rate, base model in brackets: Ring-A-Bell K77 19% (82%), K38 16% (83%), K16 12% (79%), MMA 0.4% (9%), P4D 19% (47%), I2P 9% (30%), own prompts 4% (64%).
Art styles, Table 1: LLaVA finds the style in 1% of images (37%), averaged over five styles.
