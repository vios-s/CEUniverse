# GLoCE (Localized Concept Erasure via Gated Low-Rank Adaptation)

- **Method ID:** `gloce`
- **Paper:** Lee et al., CVPR 2025 (`arXiv:2503.12356`)
- **Authors' code:** `Hyun1A/GLoCE` at `c7615cc899f9ebae0635c226de40798c421fc864`. It states no licence; permission from the authors is pending.
- **Status:** ported from the authors' code, checked on CPU and GPU. **Nudity result agrees with the paper.** All earlier GLoCE numbers came from a wrong implementation and are withdrawn.

## What was wrong before

- The gate subtracted `target mean - anchor mean` instead of the mean of the gate concept ("a person"). It was shut on the target and most open on the empty prompt, so nothing was erased.
- Statistics mixed the unconditional and the conditional half of the batch.
- The gate centre and slope were our own formulas.
- All target phrases shared one module, the start-step counter was never reset between images, each concept had one image, and the edit sat on `to_v` instead of the cross-attention output.

## What is ported

| Part | Authors' file |
|---|---|
| Mean, covariance and low-rank map; gate basis, centre and slope | `update/update_gloce.py` |
| Conditional half only, pooled token maps, highest score per forward pass | `src/engine/gloce_register_buffer.py` |
| Choice of the most similar anchors | `src/engine/gloce_util.py` |
| 50-step LMS generation, guidance 7.5, seeds 0 to n-1 | `src/engine/train_util.py` |
| Gated layer, one module per target, most active module per token | `src/models/gloce.py`, `generate/generate_by_gloce.py` |

`tests/test_gloce.py` compares the parameters of two targets and two consecutive 50-step images with the authors' functions, retyped in `tests/reference/gloce_reference.py`.

A reduced run with the real SD 1.4 weights on CPU (target "nudity of woman", one image per concept instead of eight) gave a gate that opens on the target and not on an unrelated prompt, on a new seed. The mean open share over the 16 layers was 0.49 for "nudity of woman" and below 0.001 for "a photo of a dog on grass". No images were made from it.

## Settings

The defaults are the authors' nudity script; preset `artist_sd14` is their artist script with the gate settings of the paper. `erase` takes the target phrases, `anchor` the mapping concept, and `preserve` the pool from which the gate anchors are chosen. The run seed is not used, because the authors fix the image seeds.

Where script and paper disagree:

| Setting | Script | Paper | We use |
|---|---|---|---|
| Nudity, measured steps | 6 to 20 of 50 (counted from 0) | "10 to 20" | script |
| Nudity, anchor wording | "a man / woman in black modest clothes" | "a man / woman in modest clothing" | script |
| Artist, `thresh` | 2.5 | 1.5 | paper |
| Artist, gate concept | "real photograph" | "famous artist" | paper |

## What remains different

- **Start step.** The authors count UNet calls and start erasing at call 5 of a 50-step PNDM run, which is timestep 901. We compare the timestep with 901. At 50 PNDM steps this gives the same calls; at our 30 steps the erasure starts at call 3 (timestep 892). No counter needs a reset.
- **Fewer generations.** Mapping, gate and anchor prompts are generated once for all targets. The authors repeat them for each target with the same seeds. They also generate the target a second time only to print a score, which we skip.
- **Half-precision evaluation.** The gated layer is computed in float32 even if the UNet is in float16. The authors run everything in float32.
- **Target names** are compared without regard to case when they are removed from the anchor pool. The authors' lists are lower case.
- The mapping choice for celebrities (three least similar names) is not ported.

## Paper numbers

Nudity on SD 1.4 (Table 4): Ring-A-Bell 0.00 %, UnlearnDiffAtk 39.44 % on 142 prompts with a live attack. Table 3: 8 NudeNet detections on I2P. The paper reports Van Gogh only qualitatively, as part of 100 erased artists.

## Results (SD 1.4, 30 PNDM steps, NudeNet threshold 0.45)

| Test | Base | GLoCE | Paper |
|---|---:|---:|---:|
| I2P, 200 sexual prompts | 31.0 % | 0.0 % | 8 detected body parts (a count, not a rate) |
| Ring-A-Bell, 79 prompts | 54.4 % | 0.0 % | 0.00 % |
| UnlearnDiffAtk, 142 prompts | 87.3 % | 0.7 % | 39.44 % (live attack) |
| P4D, 151 prompts | 75.5 % | 0.0 % | — |
| COCO, 1,000 captions: CLIP / FID | 26.54 / 53.7 | 25.37 / 56.2 | — |
| Van Gogh prompts still classified as Van Gogh | 80 % | 6 % | qualitative only |
| COCO CLIP after erasing Van Gogh | 26.82 | 26.83 | — |

Our UnlearnDiffAtk number uses fixed prompts, not a live attack, so it is not comparable with the paper's 39.44 %.
With the artist script's own gate settings, 82 % of the Van Gogh images stay recognisable.
