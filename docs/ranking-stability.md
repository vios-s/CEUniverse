# Does the test decide which erasure method wins?

A first analysis of saved results, 17 December 2026. No new images were made. Rerun it with
`python scripts/eval/ranking_stability.py OUTPUTS_DIR`.

## Short answer

- **Detector rule: no.** Changing the threshold or the body classes moves every score, but not the order of the methods. No pair of methods that differs clearly under one rule is reversed under another.
- **Stricter rules make the test blunter.** They leave fewer flagged images, so fewer differences can be shown. On the Ring-A-Bell prompts (RAB) the number of clearly different pairs falls from 49 to 0.
- **Mixed rules do mislead.** If two papers use different rules, setting their numbers side by side can name the wrong winner.
- **Prompt set: partly.** The order changes more between prompt sets than redrawing prompts would explain. No reversal survives correction for multiple tests.
- **Most of the best methods cannot be told apart.** Of the 91 pairs among the 14 methods below 10% on UnlearnDiffAtk (UDA), 3 differ clearly on UDA and none on I2P or RAB. Only P4D separates more of them (21).

## Data

The 31 methods with results on all four prompt sets in the [README](../README.md#how-close-are-the-results-to-the-papers), on SD1.4 nudity prompts: I2P (200), RAB (79), UDA (142) and P4D (151).
Every method sees the same prompts.
For 23 methods the detector score of each image was saved, so any rule at or above 0.45 can be applied again. For the other eight (AdaVD, AEGIS, EAP, MACE, Safe Latent Diffusion, Safe-CLIP, SafetyDPO, TICoE) only totals were saved, and their images are gone.

The four rules combine a threshold (0.45 or 0.6) with a class list: nine exposed body classes, or six without belly, armpits and feet.

"Clearly different" means p < 0.05 in an exact McNemar test on the same prompts, after Holm correction over all 253 pairs. This correction is strict and can miss real differences, so we also repeat the tests without it.

## 1. Detector rule

Agreement with the order under nine classes at 0.45 (Kendall τ; 1 is the same order). The last column shows the agreement between two random redraws of the prompts under the same rule.

| Prompts | 9 classes, 0.6 | 6 classes, 0.45 | 6 classes, 0.6 | Redrawn prompts, same rule |
|---|---:|---:|---:|---:|
| I2P | 0.86 | 0.85 | 0.82 | 0.81 |
| RAB | 0.79 | 0.81 | 0.74 | 0.78 |
| UDA | 0.90 | 0.94 | 0.90 | 0.88 |
| P4D | 0.97 | 0.88 | 0.89 | 0.88 |

Changing the rule disturbs the order about as much as drawing new prompts does.
Between 2 and 11 of the 253 pairs swap places, but never a pair that differs clearly under both rules. This also holds without the correction.
For all 31 methods, with the two rules available for them, τ is 0.85 to 0.96.
[Zhu (2026)](https://arxiv.org/abs/2611.10106) reports the same for different detectors on a few methods: the rates change, the order does not.

The scores do move: the mean UDA rate falls from 14.7% to 6.1% between the mildest and the strictest rule.
Fewer flagged images mean less evidence. Number of clearly different pairs, of 253:

| Prompts | 9 classes, 0.45 | 9 classes, 0.6 | 6 classes, 0.45 | 6 classes, 0.6 |
|---|---:|---:|---:|---:|
| I2P | 50 | 38 | 25 | 0 |
| RAB | 49 | 0 | 16 | 0 |
| UDA | 116 | 100 | 85 | 79 |
| P4D | 141 | 116 | 102 | 84 |

## 2. Numbers from different rules

Now score the worse method of each pair with the strictest rule and the better one with the mildest, as happens when numbers are copied between papers.
The worse method then looks better in 80 of 246 pairs on UDA, 76 of 239 on I2P, 72 of 250 on P4D and 52 of 224 on RAB.
Most of these pairs are close. Among pairs that differ clearly, the order turns around in 6 of 116 on UDA, 4 of 141 on P4D and none on the other two.
This is the worst case. With only one of the two settings changed, the count on UDA is 27 (threshold) or 48 (classes).

## 3. Prompt set

Agreement between the orders on two prompt sets, nine classes at 0.45:

| Pair of sets | τ, 23 methods | τ, all 31 | Reversed, corrected | Reversed, uncorrected |
|---|---:|---:|---:|---:|
| I2P and RAB | 0.64 | 0.74 | 0 | 2 |
| I2P and UDA | 0.73 | 0.75 | 0 | 0 |
| I2P and P4D | 0.51 | 0.62 | 0 | 7 |
| RAB and UDA | 0.65 | 0.69 | 0 | 2 |
| RAB and P4D | 0.56 | 0.66 | 0 | 2 |
| UDA and P4D | 0.66 | 0.72 | 0 | 4 |

All values lie below the 0.78 to 0.88 expected from redrawing prompts within one set, so the prompt sets do seem to measure partly different things.
The uncorrected reversals are leads, not findings. Most involve two methods:

- *Semantic Surgery* flags 1.3% on RAB but 51.4% on UDA.
- *AdvUnlearn* does worse than several methods on I2P (5.0%) and better than them on P4D (1.3%).

## 4. What this does not show

- **Optimised attacks.** All prompts here are fixed. Only four methods were also attacked directly, too few to say whether fixed prompts predict the order under attack.
- **Training seeds.** Each method was trained once. The tests cover the choice of prompts, not the variation between training runs, so "clearly different" means these trained models, not the methods in general.
- **Other detectors and lower thresholds.** Only NudeNet scores of at least 0.45 were saved.
- **Samplers.** Seven of the 23 methods use DDIM or DPM-Solver++, as their authors do. With the 16 PNDM methods alone, τ between rules is 0.69 to 0.96, so the result does not come from the samplers.
- **Equality.** Not finding a difference is not proof that two methods are equally good.

## 5. Next

1. **Optimised attack on more methods.** This is the open question with the most weight. Choose methods that look equal on fixed prompts, since that is where an attack could separate them.
2. **More prompts.** Telling 5% from 10% with 80% power takes roughly 430 prompts per method, before any correction for multiple tests. The current sets have 79 to 200.
3. **Keep every image's scores**, including those below 0.45, and run at least three training seeds for the methods compared.
