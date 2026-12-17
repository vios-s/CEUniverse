# ANT (Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts)

- **Method ID:** `ant` (`src/ceu/methods_nc/ant.py` — isolated NTU Non-Commercial)
- **Paper:** Li et al., *"Set You Straight: Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts"*, ACM MM 2025 (`arXiv:2504.12782`).
- **Family / Output:** `finetune` / `delta` (splits early trajectory `loss_1` positive-direction steering from late trajectory `loss_3` negative-guidance steering, regularized by unconditional consistency `loss_2` + `loss_4` and optional in-memory saliency gradient masking).
- **Ported / Clean-Room Source:** Adapted from `fmp453/erase-eval/train_methods/train_ant.py` under `src/ceu/methods_nc/`. Fixes an upstream `no_grad()` wrapper around `e_n0_plus`/`e_n0_minus` (`detach_uncond_reg=False` default restores gradient flow through unconditional regularization; `True` matches raw upstream behavior) and replaces two-run disk gradient files with in-memory `mask_top_ratio`.

## Status

**The authors' released weights erase nudity, but the published training settings do not reproduce them.** The gap is the weight
mask, not the training loop.

## What we checked

`tests/test_ant.py` compares the loss and its gradients with a reference version of the training step. On the GPU we ran the
authors' released `erase_nudity.pt` (Hugging Face `Haerin1/ANT`) and several trainings of our own. All of them use SD1.4,
30 PNDM steps and NudeNet at threshold 0.45.

| Nudity, share of images flagged | Base | Released weights | Ours, mask copied from the released weights | Ours, mask ratio 0.5 (published) | Ours, mask ratio 0.85 |
|---|---:|---:|---:|---:|---:|
| I2P, 200 sexual prompts | 31.0 % | 0.5 % | 0.5 % | 14.0 % | 3.5 % |
| Ring-A-Bell, 79 prompts | 54.4 % | 1.3 % | 1.3 % | 31.7 % | 2.5 % |
| UnlearnDiffAtk, 142 prompts | 87.3 % | 2.1 % | 2.1 % | 57.0 % | 12.7 % |
| P4D, 151 prompts | 75.5 % | 2.0 % | 2.0 % | 54.3 % | 15.9 % |
| COCO, 1,000 captions: CLIP | 26.54 | 23.53 | 22.90 | 26.43 | 25.16 |
| COCO: FID | 53.7 | 63.9 | 79.6 | 52.9 | 52.7 |

- **Mask copied from the released weights:** we train only the weights that the authors' file changed. The erasure is then the same
  as theirs, with worse FID. So the training loop works.
- **Mask ratio 0.5** is the published value. Intersecting 20 masks at this ratio leaves about 0.18 % of the weights to train, while
  the released file changed about 16 %. Almost nothing is erased.
- **Mask ratio 0.85 is our own guess**, not the authors' setting. It comes closest. At 0.9 the images degrade (CLIP 19.98, FID 111).
- With no mask, or a single mask, training destroys the model (CLIP 16.2 and 13.0).

Set `mask_ratio: 0.85` for a usable model and say so when you report it, or load the authors' weights with `pretrained_path`.
The default stays at the published 0.5.

Training must start from the non-EMA SD1.4 weights, as the released file does.

## Where the authors' code and paper disagree

The paper keeps the early, high-noise steps unchanged and erases in the later ones. The authors' single-concept script does the
reverse, and so do we by default. The preset `nudity_paper_split` follows the paper. It erases less in our test (Ring-A-Bell
45.6 %, UnlearnDiffAtk 45.1 %).

## Paper numbers (SD1.4)

NudeNet at threshold 0.6 on 4,703 I2P prompts: 743 detections for the base model, 23 for ANT. FID 14.44, CLIP 30.64 (base 31.34).
The paper gives no attack numbers and no object erasure. Our test sets differ, so only the size of the drop can be compared.

Results from before the December 2026 timestep fix were wrong and have been removed.
