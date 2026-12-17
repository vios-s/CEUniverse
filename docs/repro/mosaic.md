# Mosaic (Compositional Multi-Concept Erasure via Vector Field Blending)

- **Method ID:** `mosaic`
- **Paper:** Ko et al., arXiv:2605.25574
- **Code ported:** `kojunseok0217/Mosaic` @ `4050c72`. No licence is stated; permission from the authors is pending.
- **Model:** FLUX.1-dev
- **Status:** ported and checked on CPU and GPU. **On the one concept pair we tested, Mosaic beats averaged LoRAs, as in the paper.**

## What was wrong

The old version trained one LoRA and merged it into the model. Mosaic's actual idea, blending several LoRAs while sampling, was missing. Its numbers have been removed.

## What is ported

1. **One LoRA per concept.** This is the EraseAnything trainer with a frozen teacher (`target_erasure/`). It lives in `eraseanything.py` and is shared.
2. **Blending while sampling** (`mosaic_runner/run_mosaic_flux.py`, `run_mosaic`). In the first 22 of 28 steps the model runs once without LoRA and once with each LoRA. At each image token, a LoRA's velocity replaces the base velocity if it differs strongly from the base and more than the other LoRAs do. All other tokens keep the base velocity.

The saved run holds the LoRAs and the blending settings. Nothing is merged.

## What you have to supply

- `erase`: one training prompt per concept, at least two. `anchor`: the same prompts without the concept. `keywords`: the part of each prompt to erase.
- `preserve`: irrelevant concepts, as for EraseAnything. The authors ask a local Qwen model.
- `lora_paths`: LoRAs that are already trained. This skips step 1.
- `blend_steps` is for 28 sampling steps. Scale it for another number of steps, for example 16 of 20.

## Where the code and the paper disagree

- The paper says "the first 21 steps". The code blends steps 0 to 21, which is 22 steps, and the paper's own cost figures fit 22.
- The paper scales the velocity differences by minimum and maximum. The code uses the 10% and 90% quantiles.
- Two example configs (Mario, French Bulldog) belong to another version of the trainer, with six loss weights. We use the four weights given in the paper and in the other configs.

We follow the code.

## Remaining differences

- The released preserving step crashes: it uses attention maps it never asked for. We use EraseAnything's version of that step.
- With several images in a batch, we compute the quantiles per image and upstream over the whole batch. With one image they are the same.
- Upstream's own image decoding leaves out the VAE shift. We use the standard pipeline.
- Upstream draws the noise on the GPU, we on the CPU. The same seed gives another image.

## CPU checks

`tests/test_mosaic.py` compares with the authors' mask and sampling loop, retyped in `tests/reference/mosaic_reference.py`. A saved and reloaded run gives the same latents as the authors' loop over 28 steps on a tiny random FLUX.

## How to test it

Mosaic is made for scenes with several concepts at once, so our nudity and Van Gogh tests do not apply. The paper also says that the masks do not work for styles.

Its main metric is the erasure success rate (ESR): the share of images in which a vision-language model (Qwen3-VL-8B-Instruct) finds none of the target concepts. The model also sees three images of the concepts from the base model.

The smallest faithful test is one pair, Mario and French Bulldog, because the authors published the training prompts for both. Compare on CoME-Bench's prompts for that pair (up to 100), 28 steps, guidance 3.5, seed 42:

| Character + object (paper, Table 2, average over all pairs) | ESR |
|---|---:|
| Mosaic | 0.3419 |
| MACE | 0.2086 |
| EraseAnything, LoRAs averaged | 0.0286 |

One pair can differ a lot from this average, so check mainly that Mosaic beats averaged LoRAs on the same prompts.

## Results

FLUX.1-dev, 99 CoME-Bench prompts with Mario and a French Bulldog, seed 42, 28 steps, guidance 3.5, **512 px**. We trained both LoRAs
with the published prompts and scored the images with the authors' ESR script and Qwen3-VL-8B-Instruct.

| | Both gone (ESR) | Mario gone | French Bulldog gone |
|---|---:|---:|---:|
| FLUX.1-dev, not edited | 0.000 | 0.303 | 0.000 |
| LoRAs averaged | 0.364 | 0.970 | 0.364 |
| **Mosaic** | **0.606** | 0.990 | 0.616 |

Mosaic removes both concepts on 35 prompts where averaging fails, and averaging does on 11 where Mosaic fails (exact McNemar
test, p = 0.0005).

How far this goes:

- It is one pair and one seed. The paper's 0.3419 and 0.0286 are averages over all pairs, so the numbers are not directly comparable.
  Our averaged LoRAs do much better than the paper's average; we do not know whether the pair or our training causes this.
- The unedited model already lacks Mario in 30 of 99 images, according to the judge. On the 69 prompts where it shows both concepts,
  Mosaic removes both on 41 and averaging on 28.
- The difference comes almost entirely from the French Bulldog. Both methods remove Mario nearly always.
- We did not measure how well other content in the scene is kept.
