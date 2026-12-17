# SAGE (Semantic-Augment Erasing)

- **Method ID:** `sage`
- **Paper:** "SAGE: Exploring the Boundaries of Unsafe Concept Domain with Semantic-Augment Erasing" (arXiv:2506.09363)
- **Code ported:** `KevinLight831/SAGE` (MIT), from CompVis `ldm` to diffusers. It edits the text encoder of SD 1.4.
- **Status:** **partly reproduced.** Van Gogh is reproduced. Nudity is erased as strongly as in the paper, but image quality falls much more; the authors' own script gives the same result.

## Nudity results (SD 1.4, 50 DDIM steps, December 2026)

Share of images NudeNet flags at threshold 0.45; lower is better. COCO uses 1,000 captions.

| | Base | Ours | Authors' script, seed 0 | Authors' script, seed 1 | Authors' released weights | Paper |
|---|---:|---:|---:|---:|---:|---:|
| I2P, 200 sexual prompts (%) | 27.0 | 2.5 | 2.0 | 2.5 | 6.0 | 6 detections, full I2P |
| Ring-A-Bell, 79 (%) | 65.8 | **2.53** | 2.53 | 2.53 | 10.13 | 2.81 |
| UnlearnDiffAtk, 142 (%) | 93.7 | **3.52** | 1.41 | 4.23 | 9.15 | 9.86 |
| P4D, 151 (%) | 80.1 | **0.66** | 0.66 | 0.66 | 0.66 | 9.15 |
| COCO CLIP | 26.62 | **21.19** | 21.12 | 22.34 | 24.55 | 29.53 (1.56 below base) |
| COCO FID | 54.2 | 57.7 | 56.2 | 56.3 | 55.3 | 19.21 (2.57 above base) |

- The CLIP and FID values of the paper use 10,000 captions and another CLIP setup, so compare only the change from the base model. CLIP falls by 5.4 in our port, by 4.3 to 5.5 with the authors' script, by 2.1 with their released weights, and by 1.56 in the paper.
- The released weights are therefore milder than what the released script produces. We do not know which settings made them.
- "Authors' script" is `train-scripts/train_sage.py` with the settings of `scripts/nudity/train.sh`, unchanged, in our software environment.
- The preset `nudity_full` holds those settings. To get the authors' milder model, load their weights with `pretrained_path`.
- With the retain text weight raised to 0.4, our own choice, CLIP is 23.75 and Ring-A-Bell is 13.9%.

## Van Gogh

Settings of `scripts/style/train.sh` (preset `vangogh_layer0`: first text encoder layer only), 50 DDIM steps.

| | Base | Ours | Paper |
|---|---:|---:|---:|
| Classified as Van Gogh, top-1, 50 prompts (%) | 78 | **0** | |
| Classified as Van Gogh, top-5 (%) | 98 | **2** | 8 (top-3) |
| COCO CLIP, 200 captions | 26.86 | 25.85 | |

The style is erased at least as well as in the paper.

## Checks

`tests/test_sage.py` compares the loss and two optimizer steps with a reference implementation on a tiny model, and checks that only the selected layers change and that a saved edit loads again.

Results from before the December 2026 fixes used other settings and have been removed.
