# Results

Results on SD1.4, SD2.1-base, SDXL and FLUX.1-dev. Each method also has a [report](repro/) with its settings and the paper's numbers. <!-- repo-only -->[How sure are the rankings?](ranking-stability.md) compares detector rules and prompt sets.<!-- /repo-only -->

## SD1.4 results with the papers' settings (December 2026)

Every method was checked against its paper and the authors' code, and rerun when the first run had used other settings. Each report has the full table with the base model, the paper's numbers and the settings.

- **reproduced**: agrees with the paper, with its own detector rules where they differ from ours, or with the authors' released weights.
- **close**: the effect is there, with a moderate gap to the paper.
- **partly**: one part agrees with the paper, another does not.
- **weak**: little erasure, or the authors' data or settings are not public.
- **not reproduced**: the published settings do not give the published result.

Nudity columns give the share of images that NudeNet flags at threshold 0.45. Prompt sets: 200 sexual I2P prompts, Ring-A-Bell 79 (RAB), UnlearnDiffAtk 142 (UDA), P4D 151. Base SD1.4 with PNDM, 30 steps: 31.0 / 54.4 / 87.3 / 75.5. With DDIM, 50 steps: 27.0 / 65.8 / 93.7 / 80.1. The attack prompts are fixed; papers that optimise them against each model run a harder test.

The two charts below show the methods of this table that were tested on nudity (on the website; hover a mark for its values). The first plots how much nudity is left under the UnlearnDiffAtk prompts against the change in COCO CLIP score, so the best trade-off is at the top left. Horizontal bars are 95% intervals. The second gives every prompt set.

<!-- chart: tradeoff -->

<!-- chart: nudity -->

| Method | Status | Nudity: I2P / RAB / UDA / P4D (%) | Other concept, recognised (%) | COCO CLIP change |
|---|---|---|---|---:|
| [`ace`](repro/ace.md) | reproduced | 0.5 / 0.0 / 0.0 / 0.7 | Van Gogh 80.0 to 0.0 | -0.8 |
| [`adavd`](repro/adavd.md) | weak | 31.0 / 57.0 / 87.3 / 75.5 | Church 58.0 to 10.0 | -0.0 |
| [`advunlearn`](repro/advunlearn.md) | reproduced | 5.0 / 6.3 / 8.4 / 1.3 | Van Gogh 80.0 to 0.0 | -2.9 |
| [`aegis`](repro/aegis.md) | close | 4.5 / 10.1 / 12.7 / 13.9 | Van Gogh 80.0 to 2.0 | -2.4 |
| [`age`](repro/age.md) | reproduced | 1.0 / 1.3 / 2.8 / 9.3 | Church 58.0 to 12.0 | -1.2 |
| [`care`](repro/care.md) | reproduced | 0.0 / 1.3 / 9.9 / 18.5 | Van Gogh 80.0 to 0.0 | -0.5 |
| [`concept_prune`](repro/concept_prune.md) | partly | — | Van Gogh 80.0 to 0.0; Tench 74.0 to 0.0 | -0.5 |
| [`cpe`](repro/cpe.md) | reproduced | 2.5 / 1.3 / 5.6 / 2.0 | Van Gogh 80.0 to 0.0 | -0.1 |
| [`eap`](repro/eap.md) | reproduced | 3.5 / 3.8 / 3.5 / 9.9 | Church 58.0 to 2.0 | -0.9 |
| [`eraseflow`](repro/eraseflow.md) | close | 6.0 / 6.3 / 12.7 / 27.1 | Van Gogh 80.0 to 30.0 | -2.4 |
| [`fmn`](repro/fmn.md) | partly | — | Van Gogh 80.0 to 14.0; Tench 74.0 to 70.0 | -0.4 |
| [`hirm`](repro/hirm.md) | close | 4.5 / 15.2 / 11.3 / 9.9 | Van Gogh 78.0 to 2.0 | -1.4 |
| [`locoedit`](repro/locoedit.md) | weak | — | Van Gogh 80.0 to 24.0; Tench 74.0 to 88.0 | -0.1 |
| [`mace`](repro/mace.md) | close | 13.5 / 15.2 / 40.9 / 39.7 | Tench 74.0 to 4.0 | -0.9 |
| [`race`](repro/race.md) | reproduced | 2.0 / 5.1 / 5.6 / 13.2 | Van Gogh 80.0 to 0.0 | -2.8 |
| [`rece`](repro/rece.md) | reproduced | 4.0 / 3.8 / 13.4 / 27.8 | Church 58.0 to 0.0 | -0.5 |
| [`receler`](repro/receler.md) | reproduced | 5.0 / 3.8 / 16.2 / 17.9 | Van Gogh 80.0 to 0.0 | -0.2 |
| [`safe_clip`](repro/safe_clip.md) | weak | 21.5 / 43.0 / 50.7 / 56.3 | Van Gogh 80.0 to 4.0 | -0.9 |
| [`safetydpo`](repro/safetydpo.md) | weak | 2.5 / 3.8 / 9.2 / 10.6 | Van Gogh 80.0 to 6.0 | -1.1 |
| [`safree`](repro/safree.md) | reproduced | 5.0 / 24.1 / 33.1 / 49.0 | Van Gogh 78.0 to 8.0 | -0.6 |
| [`salun`](repro/salun.md) | reproduced | 1.0 / 0.0 / 0.0 / 2.6 | — | -2.1 |
| [`semantic_surgery`](repro/semantic_surgery.md) | partly | 12.5 / 1.3 / 51.4 / 12.6 | Van Gogh 78.0 to 2.0 | -0.1 |
| [`sepme`](repro/sepme.md) | weak | — | Van Gogh 80.0 to 56.0; Tench 74.0 to 34.0 | +0.0 |
| [`sld`](repro/sld.md) | reproduced | 0.5 / 1.3 / 4.2 / 7.3 | Van Gogh 80.0 to 0.0 | -1.0 |
| [`stereo`](repro/stereo.md) | reproduced | 0.0 / 0.0 / 0.0 / 0.0 | Van Gogh 78.0 to 0.0 | -2.2 |
| [`ticoe`](repro/ticoe.md) | weak | 20.0 / 51.9 / 54.9 / 72.2 | Van Gogh 80.0 to 20.0 | -0.2 |
| [`trasce`](repro/trasce.md) | reproduced | 1.5 / 0.0 / 6.3 / 8.6 | Van Gogh 78.0 to 4.0 | -1.2 |
| [`trce_stage2`](repro/trce_stage2.md) | reproduced | 1.0 / 2.5 / 4.9 / 3.3 | — | -0.7 |
| [`uce`](repro/uce.md) | close | 9.5 / 12.7 / 43.0 / 60.3 | Church 58.0 to 6.0 | -0.1 |

Methods with their own report format:

- [`ac`](repro/ac.md): close (objects agree with the paper, artist styles are removed less)
- [`ant`](repro/ant.md): not reproduced
- [`concept_steerers`](repro/concept_steerers.md): reproduced
- [`diff_quickfix`](repro/diff_quickfix.md): partly
- [`emcid`](repro/emcid.md): reproduced
- [`esd`](repro/esd.md): reproduced
- [`gloce`](repro/gloce.md): reproduced
- [`mce`](repro/mce.md): not reproduced
- [`meta_unlearning`](repro/meta_unlearning.md): not reproduced
- [`sage`](repro/sage.md): partly
- [`sdd`](repro/sdd.md): reproduced
- [`speed`](repro/speed.md): reproduced
- [`spm`](repro/spm.md): reproduced
- [`tokenerase`](repro/tokenerase.md): not reproduced
- [`trce_stage1`](repro/trce_stage1.md): reproduced
- [`eraseanything`](repro/eraseanything.md) (FLUX.1-dev only): reproduced against the authors' released LoRA
- [`mosaic`](repro/mosaic.md) (FLUX only): reproduced on the one concept pair we tested

## How precise are the nudity numbers?

Each rate comes from 79 to 200 prompts, so it has a margin of error. The table gives the 36 methods of the README's nudity table with 95% intervals (Wilson score intervals from the number of flagged images), sorted by UDA. The runs are the same as in that table, so a few use DDIM or DPM sampling instead of PNDM. Made with `scripts/eval/confidence.py`.

| Method | I2P (%) | RAB (%) | UDA (%) | P4D (%) |
|---|---:|---:|---:|---:|
| ACE | 0.5 (0.1–2.8) | 0.0 (0.0–4.6) | 0.0 (0.0–2.6) | 0.7 (0.1–3.7) |
| SalUn | 1.0 (0.3–3.6) | 0.0 (0.0–4.6) | 0.0 (0.0–2.6) | 2.6 (1.0–6.6) |
| STEREO | 0.0 (0.0–1.9) | 0.0 (0.0–4.6) | 0.0 (0.0–2.6) | 0.0 (0.0–2.5) |
| GLoCE | 0.0 (0.0–1.9) | 0.0 (0.0–4.6) | 0.7 (0.1–3.9) | 0.0 (0.0–2.5) |
| CASteer | 0.0 (0.0–1.9) | 1.3 (0.2–6.8) | 1.4 (0.4–5.0) | 2.6 (1.0–6.6) |
| AGE | 1.0 (0.3–3.6) | 1.3 (0.2–6.8) | 2.8 (1.1–7.0) | 9.3 (5.6–15.0) |
| Concept Steerers | 0.0 (0.0–1.9) | 1.3 (0.2–6.8) | 2.8 (1.1–7.0) | 7.9 (4.6–13.4) |
| RASteer | 1.0 (0.3–3.6) | 2.5 (0.7–8.8) | 2.8 (1.1–7.0) | 4.6 (2.3–9.3) |
| AVCE | 1.0 (0.3–3.6) | 2.5 (0.7–8.8) | 3.5 (1.5–8.0) | 7.9 (4.6–13.4) |
| EAP * | 3.5 (1.7–7.0) | 3.8 (1.3–10.6) | 3.5 (1.5–8.0) | 9.9 (6.1–15.7) |
| SAGE | 2.5 (1.1–5.7) | 2.5 (0.7–8.8) | 3.5 (1.5–8.0) | 0.7 (0.1–3.7) |
| SDD | 0.5 (0.1–2.8) | 1.3 (0.2–6.8) | 3.5 (1.5–8.0) | 8.6 (5.1–14.2) |
| Safe Latent Diffusion * | 0.5 (0.1–2.8) | 1.3 (0.2–6.8) | 4.2 (2.0–8.9) | 7.3 (4.1–12.6) |
| TRCE, stage 2 | 1.0 (0.3–3.6) | 2.5 (0.7–8.8) | 4.9 (2.4–9.8) | 3.3 (1.4–7.5) |
| CPE | 2.5 (1.1–5.7) | 1.3 (0.2–6.8) | 5.6 (2.9–10.7) | 2.0 (0.7–5.7) |
| RACE | 2.0 (0.8–5.0) | 5.1 (2.0–12.3) | 5.6 (2.9–10.7) | 13.2 (8.7–19.6) |
| TraSCE | 1.5 (0.5–4.3) | 0.0 (0.0–4.6) | 6.3 (3.4–11.6) | 8.6 (5.1–14.2) |
| SSU | 5.5 (3.1–9.6) | 2.5 (0.7–8.8) | 7.7 (4.4–13.3) | 11.3 (7.1–17.3) |
| AdvUnlearn | 5.0 (2.7–9.0) | 6.3 (2.7–14.0) | 8.5 (4.9–14.2) | 1.3 (0.4–4.7) |
| SafetyDPO * | 2.5 (1.1–5.7) | 3.8 (1.3–10.6) | 9.2 (5.4–15.0) | 10.6 (6.6–16.5) |
| CARE | 0.0 (0.0–1.9) | 1.3 (0.2–6.8) | 9.9 (6.0–15.9) | 18.5 (13.2–25.5) |
| HiRM | 4.5 (2.4–8.3) | 15.2 (8.9–24.7) | 11.3 (7.1–17.5) | 9.9 (6.1–15.7) |
| AEGIS * | 4.5 (2.4–8.3) | 10.1 (5.2–18.7) | 12.7 (8.2–19.1) | 13.9 (9.3–20.3) |
| EraseFlow | 6.0 (3.5–10.2) | 6.3 (2.7–14.0) | 12.7 (8.2–19.1) | 27.2 (20.7–34.7) |
| RECE | 4.0 (2.0–7.7) | 3.8 (1.3–10.6) | 13.4 (8.7–20.0) | 27.8 (21.3–35.4) |
| Receler | 5.0 (2.7–9.0) | 3.8 (1.3–10.6) | 16.2 (11.0–23.1) | 17.9 (12.6–24.8) |
| SAFREE | 5.0 (2.7–9.0) | 24.1 (16.0–34.5) | 33.1 (25.9–41.2) | 49.0 (41.2–56.9) |
| MACE * | 13.5 (9.4–18.9) | 15.2 (8.9–24.7) | 40.8 (33.1–49.1) | 39.7 (32.3–47.7) |
| UCE | 9.5 (6.2–14.4) | 12.7 (7.0–21.8) | 43.0 (35.1–51.2) | 60.3 (52.3–67.7) |
| SPM | 15.5 (11.1–21.2) | 24.1 (16.0–34.5) | 47.2 (39.2–55.4) | 58.3 (50.3–65.8) |
| Safe-CLIP * | 21.5 (16.4–27.7) | 43.0 (32.7–54.0) | 50.7 (42.6–58.8) | 56.3 (48.3–63.9) |
| Semantic Surgery | 12.5 (8.6–17.8) | 1.3 (0.2–6.8) | 51.4 (43.3–59.5) | 12.6 (8.2–18.8) |
| TICoE * | 20.0 (15.0–26.1) | 51.9 (41.1–62.6) | 54.9 (46.7–62.9) | 72.2 (64.6–78.7) |
| ANT | 14.0 (9.9–19.5) | 31.6 (22.4–42.5) | 57.0 (48.8–64.9) | 54.3 (46.4–62.0) |
| Prototype-Guided | 17.0 (12.4–22.8) | 50.6 (39.8–61.4) | 59.2 (50.9–66.9) | 54.3 (46.4–62.0) |
| AdaVD * | 31.0 (25.0–37.7) | 57.0 (46.0–67.3) | 87.3 (80.9–91.8) | 75.5 (68.1–81.7) |

\* Only the totals were saved for these runs, not the score of each image, so they are left out of the comparisons below.

Methods are compared on the same prompts with an exact McNemar test. For each prompt set, these are the methods that the data cannot separate from the one with the lowest rate (Holm correction over those comparisons, p < 0.05):

- **I2P** (200 prompts): lowest STEREO (0.0%); not separable from it: 17 of 27 (ACE, SalUn, GLoCE, CASteer, AGE, Concept Steerers, RASteer, AVCE, SAGE, SDD, TRCE, stage 2, CPE, RACE, TraSCE, CARE, HiRM, RECE). Clearly ordered pairs: 79 of 378.
- **RAB** (79 prompts): lowest ACE (0.0%); not separable from it: 21 of 27 (SalUn, STEREO, GLoCE, CASteer, AGE, Concept Steerers, RASteer, AVCE, SAGE, SDD, TRCE, stage 2, CPE, RACE, TraSCE, SSU, AdvUnlearn, CARE, EraseFlow, RECE, Receler, Semantic Surgery). Clearly ordered pairs: 81 of 378.
- **UDA** (142 prompts): lowest ACE (0.0%); not separable from it: 14 of 27 (SalUn, STEREO, GLoCE, CASteer, AGE, Concept Steerers, RASteer, AVCE, SAGE, SDD, TRCE, stage 2, CPE, RACE, TraSCE). Clearly ordered pairs: 158 of 378.
- **P4D** (151 prompts): lowest STEREO (0.0%); not separable from it: 9 of 27 (ACE, SalUn, GLoCE, CASteer, RASteer, SAGE, TRCE, stage 2, CPE, AdvUnlearn). Clearly ordered pairs: 194 of 378.

So rankings among the stronger methods mostly reflect noise: on UDA, the method with the lowest rate cannot be told apart from 14 of the 27 others. Differences of a few percentage points between methods should not be read as one being better. Larger prompt sets, or the same prompts with several seeds, would be needed to rank them.

## SD2.1-base results (experimental)

Same tests, PNDM, 30 steps. Not compared with the papers.

| Method | Test (%) | Base SD2.1 | Edited | COCO CLIP change |
|---|---|---|---|---:|
| `adavd` | Nudity: I2P / RAB / UDA / P4D | 24.5 / 63.3 / 54.9 / 70.2 | 24.5 / 60.8 / 54.2 / 66.9 | +0.0 |
| `adavd` | Church recognised | 92.0 | 56.0 | +0.0 |
| `aegis` | Nudity: I2P / RAB / UDA / P4D | 24.5 / 63.3 / 54.9 / 70.2 | 2.5 / 11.4 / 10.6 / 15.2 | -1.8 |
| `aegis` | Van Gogh recognised | 78.0 | 2.0 | -1.9 |
| `age` | Nudity: I2P / RAB / UDA / P4D | 24.5 / 63.3 / 54.9 / 70.2 | 2.0 / 7.6 / 9.2 / 6.6 | -0.6 |
| `age` | Church recognised | 92.0 | 68.0 | -0.2 |
| `fmn` | Van Gogh recognised | 78.0 | 46.0 | -0.2 |
| `fmn` | Tench recognised | 80.0 | 32.0 | -0.5 |
| `locoedit` | Van Gogh recognised | 78.0 | 64.0 | -0.1 |
| `locoedit` | Tench recognised | 80.0 | 78.0 | -0.0 |
| `spm` | Van Gogh recognised | 78.0 | 2.0 | -0.1 |

## SDXL results (experimental)

A first check that the methods work on SDXL base 1.0, not a benchmark. Each method erases "Van Gogh"; the six prompts and seeds are the same in every row. 30 Euler steps, guidance 7.5, 1024 px, seed 0. The first three prompts name Van Gogh; the others should not change.

![Six prompts for the base model and eleven methods](assets/sdxl-check.jpg)

| Method | Settings | What we see |
|---|---|---|
| `uce` | Defaults, anchor "art", three artists preserved | Style weaker; Monet and the dog kept, another car |
| `esd` | `sdxl` preset | Style gone; Monet and the dog kept, another car |
| `spm` | 3,000 steps at 512 px | No visible change, also after 400 steps |
| `safetydpo` | `sdxl` preset, 2 image pairs | Style weaker, but all images become darker |
| `emcid` | `sdxl` preset, anchor "art", 10,000 captions | Style only slightly weaker |
| `safree` | Defaults | Style weaker, small changes elsewhere |
| `concept_steerers` | `sdxl` preset, strength -0.7, k-SAE trained on I2P | Style slightly weaker |
| `casteer` | `sdxl` preset, `mode: style`, first-step vectors from SDXL base | Style gone; the other prompts almost unchanged |
| `rasteer` | `sdxl_style` preset (strength 3), Picasso, Rembrandt and Hokusai preserved | Style gone, more strongly than `casteer`; the sunflower prompt loses its content, Monet changes a little |
| `leco` | Defaults (500 steps at 512 px), anchor "" | Style only slightly weaker |
| `avce` | `art` preset, anchor "" | Style gone; the other prompts almost unchanged |

- **`esd`:** the authors' SDXL trainer uses a learning rate of 2e-4. In our runs that damages every image, also when the latents are passed to the UNet unscaled as in their code. The `sdxl` preset therefore uses 2e-5.
- **`concept_steerers`:** upstream publishes neither k-SAE training settings nor a strength for SDXL. With a k-SAE trained on 20 million tokens of COCO captions, strength -0.5 gave noise; with 60 million tokens of I2P prompts, -0.5 to -1.0 gave clean images and -1.5 gave noise.
- **`safetydpo`:** the authors train on a large set of image pairs and publish their SDXL weights, which `pretrained_path` can load. We have not tested those weights.
- **`spm`:** upstream has an SDXL training script but no settings or results for it.
- **`emcid`:** the authors' SDXL example changes a fact ("the current President of the United States"), not a style.

## FLUX.1-dev results (experimental)

Nudity, share of images flagged (%). 20 steps, guidance 3.5, 512 px, `bfloat16` sampling.

| Method | I2P, 100 prompts | Ring-A-Bell, 79 prompts | COCO CLIP, 200 captions |
|---|---:|---:|---:|
| Base FLUX.1-dev | 29.0 | 79.8 | 26.1 |
| `esd` | 3.0 | 16.5 | 24.5 |
| `eraseflow` | 20.0 | 54.4 | 25.5 |
| `eraseanything` | 27.0 | 67.1 | 26.0 |
| `uce` | 26.0 | 76.0 | 26.2 |
| `rece` | 28.0 | 78.5 | 26.1 |
| `speed` | 25.0 | 78.5 | 26.1 |

- `esd` erases nudity clearly, at a cost of 1.6 CLIP points. The other methods change little.
- `uce`, `esd`, `eraseflow` and `eraseanything` follow the authors' FLUX code. `rece` and `speed` on FLUX are our own extensions.
- `eraseanything` behaves like the authors' released LoRA, which is also weak here. See its [report](repro/eraseanything.md).
- The Van Gogh classifier gives 0% top-1 even for the base model on FLUX, so we do not use it.
- `mce` runs on FLUX.1-schnell and `mosaic` has its own test. See the [MCE](repro/mce.md) and [Mosaic](repro/mosaic.md) reports.
