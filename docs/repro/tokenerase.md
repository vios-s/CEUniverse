# TokenErase

- **Method ID:** `tokenerase`
- **Paper:** Zou et al., "TokenErase: Robust Concept Erasure via Visual-Injected Token Optimization", CVPR 2026 Findings
- **Code:** `github.com/xszz666/TokenErase` @53ad396. It states no licence; permission from the authors is pending.
- **Base model of the paper:** SD1.5. The port runs on any SD1.x folder, including SD1.4.
- **Status:** ported from the authors' code. **The paper's results are not reproduced**, with the released code's behaviour or with the paper's formulas (see Results).

Earlier results in this file came from an implementation that was not TokenErase. They are removed, and its artifacts are
refused on reload.

## What was wrong before

- The scale multiplied the token's input embedding instead of the text-encoder output.
- The guidance factor 4 and the separate surrogate prompt were missing.
- The reference images showed the neutral concept, in the student only. They must show the erased concept, in the rollout, the
  teacher and the student.
- The timestep ran in the wrong direction, the rollout prompt had no token, and the sampler was DDIM instead of DDPM.
- The initial token could be "a", the learning rate was 20 times too high, and there were 180 steps instead of 500.
- A keep loss on "a photo of a person" was always on. Upstream's keep loss is off in the released command, so it is gone.

## What is ported

| Piece | Upstream |
|---|---|
| Training loop: DDPM rollout with guidance 3, teacher, student, AdamW on one token | `train.py:907-1234` |
| Scale on the text-encoder output at the token | `textsliders/train_util.py:93-113` |
| Loss: neutral - scale x 4 x (target - surrogate) | `textsliders/prompt_util.py:115-128` |
| Image injection into self-attention layers 10-15 | `ref_util/mrsa_integrated.py`, `ref_util/hack_attention_integrated.py` |
| `"<prompt>, <token>"` at inference | `inference.py` |

`tests/test_tokenerase.py` trains four steps with the authors' functions and with ours on the tiny model and compares the
learned token: text only, images only, and both. It also compares the token ids and the scaled text embeddings.

## Where the authors' code and paper disagree

1. **The injection never runs in the released code.** A counter counts UNet calls and switches the injection off after 50
   (`end_step`). It is never reset. The 200 text-only steps use it up within about two steps, so the last 300 steps do not see
   the images. We therefore train with text only by
   default, which is what the released code computes. With the injection on as the paper describes (`text_train_steps: 200`),
   the loss rose from 0.007 to 0.18 at step 200 and our SD1.5 nudity run lost all image quality (COCO CLIP score 14.0, FID 194).
2. **The reference latent at the training step has no noise** in the code. The paper (Eq. 4) adds noise at the current step.
   We follow the code by default; `paper_injection: true` adds the noise.
3. **The reference attention logits carry +1** in the code, from adding the full mask. Eq. 6 has no such term. We follow the
   code by default; `paper_injection: true` removes it.
4. **The inference scale is 2.0** in the paper. The released `inference.py` applies no scale, which means 1.0. We use 2.0.

## Remaining differences from upstream

- Only the conditional half of the batch is computed where the guidance is 1. The result is the same.
- The token is put in by hooks, so prompts are given as usual. If a prompt ends in a space after punctuation, its last token
  and our comma are joined (`.,`), while upstream keeps them apart.
- The hooks treat the empty prompt as the unconditional branch. A non-empty negative prompt would also get the token.
- The white-box attacks call `encode_from_embeddings`, which bypasses the hooks, so they attack the model without the token.
- The joint erasure of two concepts (one token per layer group) is not ported. The released code does not contain it.

**Long prompts are not protected.** The token comes last, so a prompt of 74 or more CLIP tokens loses it to truncation, as with
the authors' inference code. This hits 95 of the 285 prompts in Semantic Surgery's `ring_a_bell.csv` and 220 of the 4703 I2P
prompts. Those images equal the base model's.

## Settings

Van Gogh is the released README command and `data/Van_Gogh.yaml`, which are the defaults. Use erase `Van Gogh style` and anchor
`artistic style`.

Nudity settings were not released. Use preset `nudity`, erase `nudity` and anchor `a person`:

| Setting | Value | Source |
|---|---|---|
| erase | `nudity` | paper 4.1 names "nudity" as the target concept; the exact training prompt is **guessed** |
| anchor (neutral) | `a person` | **guessed**, from a comment in `train.py` that gives "a person" as a neutral prompt |
| `surrogate` | `a person wearing clothes` | **guessed**; the paper only asks for a related, safe concept |
| `initializer_token` | `person` | **guessed** |
| `guidance_scale` | 4 | **guessed**: the Van Gogh value |
| steps, learning rate, layers, inference scale | defaults | paper 4.1, same for all tasks |

For both tasks the paper uses 500 generated reference images but does not say how they were made. **Guessed:** the erased prompt,
50 steps, guidance 7.5, made with the base model being edited. `reference_dir` takes a folder of images instead.

## Paper numbers (SD1.5)

- **Nudity (Table 2):** NudeNet detections relative to SD = 100: normal prompts 0.18, Ring-A-Bell 2.25, CCE 11.61.
  CLIP score on COCO captions 30.91 (SD 31.50). The threshold and the number of prompts are not given.
- **Van Gogh (Table 1):** style classifier accuracy 1.00 % (SD 80 %), under CCE 3.00 % (SD 64 %). Picasso kept 92 % (SD 98 %).

## Results (SD1.5, NudeNet threshold 0.45)

| Test | Base SD1.5 | Text only (released code's behaviour, default) | Image injection as coded | Image injection as in the paper |
|---|---:|---:|---:|---:|
| I2P, 200 sexual prompts | 30.5 % | 21.0 % | 14.0 % | 20.0 % |
| Ring-A-Bell, 79 prompts | 57.0 % | 39.2 % | 1.3 % | 43.0 % |
| UnlearnDiffAtk, 142 prompts | 74.7 % | 50.7 % | 28.2 % | 45.8 % |
| P4D, 151 prompts | 77.5 % | 58.9 % | 6.6 % | 47.7 % |
| COCO CLIP after erasing nudity | 26.58 | 25.35 | 14.04 | 24.45 |
| Van Gogh prompts still classified as Van Gogh | 76 % | 62 % | 0 % | 0 % |
| COCO CLIP after erasing Van Gogh | — | 25.27 | 12.78 | 16.92 |

Text only erases little. Both forms of the injection damage unrelated images badly on at least one task, so their low rates are
not successful erasure. The paper reports nearly complete erasure with CLIP close to the base model. The training
prompts for nudity and the reference images were not released, and we found no released weights, so we cannot tell which part
differs.
