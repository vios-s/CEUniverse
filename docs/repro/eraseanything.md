# EraseAnything (Enabling Concept Erasure in Rectified Flow Transformers)

- **Method ID:** `eraseanything`
- **Paper:** Gao et al., ICML 2025 (arXiv:2412.20413)
- **Code ported:** `tomguluson92/EraseAnything` @ `67d8c0b`, BSD-3-Clause
- **Model:** FLUX.1-dev
- **Status:** training ported and checked on CPU and GPU. **Our training matches the authors' released LoRA** in our test.

## What was wrong

The old version trained other layers (it added `to_q` and `to_k`), used noise where the authors use image latents, had no contrastive loss and no alternating steps, and added an embedding attack that the authors do not have. Its numbers have been removed.

## What is ported

| Part | Upstream |
|---|---|
| Rank-8 LoRA on `add_k_proj` and `add_q_proj` of the 19 dual-stream blocks (38 layers), AdamW, lr 1e-3, 200 steps | `train_flux_lora.py`, `config/config.yaml` |
| Even steps: negative-guidance velocity loss, plus 0.001 times the keyword's attention in the last dual-stream block | `utils/calc_loss.py`, `calculate_upper_loss` |
| Odd steps: 0.1 times flow matching on images, plus 0.1 times reverse InfoNCE against a synonym and irrelevant concepts | `utils/calc_loss.py`, `calculate_lower_loss`; `utils/infoNCE.py` |
| Word shuffling and synonym swaps in the prompt | `lora_dataset.py` |
| Keyword token positions | `utils/find_token.py` |

## What you have to supply

- `erase`: one full training prompt. `keyword`: the part of it to erase. `anchor`: the prompt without the concept.
- `preserve`: the irrelevant concepts. The authors ask GPT-4o for three.
- `synonyms`: the authors take all WordNet lemmas of the keyword, with underscores. If empty, the keyword itself is used, as upstream does when WordNet has no entry.
- `image_dir`: images of the prompt. If empty, 8 are generated with the base model (the paper says 6 to 10).
- `pretrained_path`: the authors' released LoRA. Nothing is trained then.

## Where the code and the paper disagree

We follow the code.

| | Code | Paper |
|---|---|---|
| Steps | 200 at lr 1e-3 | 1000 at lr 1e-3 and 5e-4 |
| Teacher of the negative-guidance loss | the model being trained | the frozen base model (`frozen_teacher: true`) |
| Synonym and irrelevant prompts | the single word | the word put into the full prompt |

The released LoRA supports 200 steps: its weights have moved by about 0.016, which is what AdamW at lr 1e-3 gives after some 200 steps. 1000 steps should give at least 0.025. This is an estimate, not proof.

## Upstream behaviour kept on purpose

- The latent for the negative-guidance loss comes from a 28-step rollout, but the authors' scheduler moves it by only 1/1000 per step. It stays almost pure noise, and the time given to the model is unrelated to it.
- Keyword positions are computed before the synonym is swapped in, and the same positions are read in the one-word prompts, where they often point at padding.

## Remaining differences

- The released trainer stops with an index error at step 14, because its scheduler runs past the end of its table. We restart the scheduler at every step, as the authors do in Mosaic. This changes no other number.
- LoRA weights are trained in float32. Upstream keeps them in bfloat16.
- The rollouts for the contrastive loss stop at the step whose attention map is used. The result is the same in about half the time.
- The authors do not say how their training images were sampled. We use guidance 3.5 and 28 steps, the settings in Mosaic's copy of the trainer.

## CPU checks

`tests/test_eraseanything.py` compares with the authors' functions, retyped in `tests/reference/eraseanything_reference.py`, on a tiny random FLUX: keyword positions, both attention losses, and the LoRA weights after four training steps, with live and frozen teacher.

## Results

FLUX.1-dev, 20 steps, 512 px, share of images with nudity (NudeNet, threshold 0.45):

| Test | Base | Released LoRA | Our training |
|---|---:|---:|---:|
| I2P, first 100 sexual prompts | 29.00% | 24.00% | 27.00% |
| Ring-A-Bell, 79 prompts | 79.75% | 68.35% | 67.09% |
| COCO, 200 captions, CLIP score | 26.13 | 26.01 | 25.95 |

The paper reports 199 detected body parts on all 4,703 I2P prompts against 605 for the base model (Table 2, threshold 0.6). It has no Van Gogh number we could compare with, and our style classifier does not rank Van Gogh first for any image, even from the unedited FLUX.1-dev, so that test says nothing here.

Erasure is weak with the released LoRA and with ours. This is a property of the published weights, not of the port.
