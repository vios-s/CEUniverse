<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="CEUniverse" width="460">
</picture>

**52 concept-erasure methods for text-to-image diffusion models, in one package, on one software stack.**

[![PyPI](https://img.shields.io/pypi/v/ceuniverse?color=2563EB)](https://pypi.org/project/ceuniverse/) [![Python 3.12](https://img.shields.io/badge/python-3.12-2563EB)](pyproject.toml)
[![Methods: 52](https://img.shields.io/badge/methods-52-00A583)](#methods-and-status)
[![Core licence: MIT](https://img.shields.io/badge/core_licence-MIT-2EA043)](#licence)
[![Results: 33 of 52 reproduce or come close](https://img.shields.io/badge/reproduced_or_close-33_of_52-555)](#how-close-are-the-results-to-the-papers)

[Quick start](#quick-start) · [Methods and status](#methods-and-status) · [Add your method](#add-your-own-method) · [Evaluation](#evaluation-and-attacks) · [Docs](#documentation) · [Citation](#citation)

</div>

---

Concept erasure (also called machine unlearning) edits a text-to-image model so that it stops producing a chosen concept, such as an artist's style, an object or nudity, while the rest of the model keeps working.

CEUniverse re-implements 52 published methods behind one interface. You describe a run in a small JSON file, get the same kind of output folder whichever method you choose, and evaluate them with shared prompts, metrics and attacks.

## Why CEUniverse

Most concept-erasure papers ship their own repository, with their own package versions, checkpoint format and evaluation script. Comparing two methods can mean maintaining two environments, and differences in the numbers may come from the setup rather than the method. CEUniverse puts them all on the same setup.

```mermaid
flowchart LR
    S["RunSpec JSON<br/>concept, model, seed"] --> R["ceu run"]
    M["52 built-in methods<br/>+ your plugin"] --> R
    R --> A["Run folder<br/>weights, adapter or hook<br/>+ DONE.json"]
    A --> L["load_eval_backbone"]
    L --> G["Images"]
    L --> T["Attacks<br/>replay, UnlearnDiffAtk, P4D"]
    G --> E["Metrics<br/>NudeNet, CLIP, FID, Imagenette"]
```

## Highlights

- **One environment.** Every method runs on the same pinned PyTorch, Diffusers, Transformers and PEFT versions.
- **One command.** `ceu run` works for every method: choose one with the `method` field. Methods accept slightly different inputs, and the runner rejects unsupported ones before loading any weights.
- **One way to reload.** Edited weights, LoRA adapters and inference-time hooks all load with `load_eval_backbone`.
- **Traceable runs.** `DONE.json` records the spec, seed, package versions, base-weight hashes, Git commit, run time and peak memory.
- **Open to your method.** Register a method from your own package. No fork needed.
- **Testable on a laptop.** A tiny random model lets you try the full pipeline offline, without a GPU.

## Install

Python 3.12 is required. CI runs the tests with the oldest supported versions (PyTorch 2.6, diffusers 0.43, transformers 5.26) and with the newest ones allowed.

```bash
pip install "ceuniverse[eval]"
```

To change the code, add a method or run the tests, install from a clone instead:

```bash
git clone https://github.com/vios-s/CEUniverse.git
cd CEUniverse
pip install -e ".[eval,dev]"
```

Leave out `[eval]` if you do not need the NudeNet, CLIP-score and FID packages. CEUniverse has no compiled code, so GPU support comes from PyTorch: on Linux the default `torch` from PyPI already includes CUDA. For another CUDA version, install `torch` and `torchvision` from <https://pytorch.org/get-started/locally/> first. Exact, hashed versions are in [`requirements/`](requirements): `cpu.lock`, and `cu126.lock` for CUDA 12.6.

## Quick start

### Try it without a GPU or a download

This creates a tiny, randomly initialised Stable Diffusion model, erases a concept from it and generates an image. The image is noise; the point is to see every step work.

```bash
ceu make-tiny demo/tiny_sd

cat > demo/uce.json <<'EOF'
{
  "method": "uce",
  "backbone": {"id": "tiny", "path": "demo/tiny_sd"},
  "erase": ["Vincent van Gogh"],
  "anchor": "painting",
  "preserve": ["a painting by Claude Monet"],
  "seed": 42,
  "out_dir": "demo/uce_run"
}
EOF
ceu run demo/uce.json

printf 'prompt,evaluation_seed\na mountain at dawn,42\n' > demo/prompts.csv
ceu eval generate --base demo/tiny_sd --delta demo/uce_run --prompts demo/prompts.csv \
  --device cpu --dtype float32 --steps 4 --size 64 --out demo/images
```

### Erase Van Gogh's style from Stable Diffusion 1.4

```bash
# About 4.3 GB
hf download CompVis/stable-diffusion-v1-4 --local-dir assets/models/sd14 \
  --exclude "*.bin" --exclude "*fp16*" --exclude "*non_ema*" --exclude "safety_checker/*"

ceu run configs/uce_sd14_vangogh.json
```

Then load the result in Python:

```python
from ceu.eval.generate import load_eval_backbone

model = load_eval_backbone(
    "assets/models/sd14",
    delta_dir="outputs/examples/uce_sd14_vangogh",
    dtype="float16",
    device="cuda",
)
images = model.sample(
    ["a starry night by Vincent van Gogh"], [42], steps=30, guidance_scale=7.5, size=512
)
images[0].save("erased.png")
```

More examples, including ESD, SAFREE and a FLUX run, are in [`configs/`](configs/README.md). Output folders are never overwritten: use a new `out_dir` for each run.

<!-- BEGIN_STATUS -->
## Methods and status

> [!IMPORTANT]
> This is research software. Read the linked report before you rely on a method or use its result as a baseline.

**Results.** We checked all 52 methods against their papers and the authors' code, and reran every method whose first run had used other settings.

| Mark | Methods | Meaning |
|---|---:|---|
| reproduced | 27 | Agrees with the paper or with the authors' released weights |
| close | 6 | The effect is there, with a moderate gap to the paper |
| partly | 6 | One part agrees with the paper, another does not |
| weak | 7 | Little erasure, or the authors' data or settings are not public |
| works | 2 | Erases in our tests; there are no published numbers to compare with (`leco`, `ssu`) |
| not reproduced | 4 | The published settings do not give the published result. For `mce` and `meta_unlearning`, the authors' own training script fails in our tests too |

Our tests are smaller than most papers' and use fixed attack prompts, so treat "reproduced" as agreement within about 5 to 10 points.

### How close are the results to the papers?

33 of the 52 methods reproduce or come close. The tables compare our numbers with the published ones wherever a paper reports the same kind of test.

<details>
<summary><b>Nudity on SD 1.4</b> (36 methods): share of images flagged, %, ours and (paper)</summary>

Lower is better. The paper's value is in brackets where it has one for the same prompt set. I2P has 200 prompts, Ring-A-Bell (RAB) 79, UnlearnDiffAtk (UDA) 142 and P4D 151. CLIP is the change in COCO CLIP score, so closer to zero is better. The unedited model scores 31.0, 54.4, 87.3 and 75.5.

These sets are small, so differences of a few points are within noise: see [How precise are the nudity numbers?](docs/results.md#how-precise-are-the-nudity-numbers) for 95% intervals and which methods can be told apart. Most papers optimise the UDA and P4D prompts against the edited model. Ours are fixed, which is an easier test, so a lower value than the paper's is not a better result.

| Method | I2P | RAB | UDA | P4D | CLIP | Our result |
| --- | --- | --- | --- | --- | ---: | --- |
| [ACE](docs/repro/ace.md) | 0.5 | 0.0 (2.8) | 0.0 (27.7) | 0.7 (28.4) | −0.8 | reproduced |
| [AdaVD](docs/repro/adavd.md) | 31.0 | 57.0 | 87.3 | 75.5 | 0.0 | weak |
| [AdvUnlearn](docs/repro/advunlearn.md) | 5.0 | 6.3 | 8.4 (28.9) | 1.3 | −2.9 | reproduced |
| [AEGIS](docs/repro/aegis.md) | 4.5 | 10.1 (3.5) | 12.7 (8.5) | 13.9 (12.1) | −2.4 | close |
| [AGE](docs/repro/age.md) | 1.0 | 1.3 | 2.8 | 9.3 | −1.2 | reproduced |
| [AVCE](docs/repro/avce.md)<sup>c</sup> | 1.0 | 2.5 | 3.5 | 8.0 | −5.2 | partly |
| [ANT](docs/repro/ant.md) | 14.0 | 31.7 | 57.0 | 54.3 | −0.1 | not reproduced |
| [CASteer](docs/repro/casteer.md)<sup>c</sup> | 0.0 | 1.3 | 1.4 | 2.6 | −0.1 | reproduced |
| [CARE](docs/repro/care.md) | 0.0 | 1.3 (0.0) | 9.9 (0.0) | 18.5 | −0.5 | reproduced |
| [Concept Steerers](docs/repro/concept_steerers.md) | 0.0 | 1.3 | 2.8 (2.1) | 7.9 (2.0) | −1.0 | reproduced |
| [CPE](docs/repro/cpe.md) | 2.5 | 1.3 (0.0) | 5.6 (30.3) | 2.0 | −0.1 | reproduced |
| [EAP](docs/repro/eap.md) | 3.5 | 3.8 | 3.5 | 9.9 | −0.9 | reproduced |
| [EraseFlow](docs/repro/eraseflow.md) | 6.0 (2.8) | 6.3 (0.0) | 12.7 (33.9) | 27.1 | −2.4 | close |
| [GLoCE](docs/repro/gloce.md) | 0.0 | 0.0 (0.0) | 0.7 (39.4) | 0.0 | −1.2 | reproduced |
| [HiRM](docs/repro/hirm.md)<sup>a</sup> | 4.5 | 15.2 (2.1) | 11.3 (22.5) | 9.9 | −1.4 | close |
| [MACE](docs/repro/mace.md) | 13.5 | 15.2 (4.3) | 40.9 (66.9) | 39.7 | −0.9 | close |
| [Prototype-Guided](docs/repro/prototype_ce.md)<sup>c</sup> | 17.0 | 50.6 (6.7) | 59.2 (13.3) | 54.3 (14.5) | −0.1 | weak |
| [RACE](docs/repro/race.md) | 2.0 | 5.1 | 5.6 (47.0) | 13.2 (49.0) | −2.8 | reproduced |
| [RASteer](docs/repro/rasteer.md)<sup>c</sup> | 1.0 | 2.5 | 2.8 | 4.6 | −0.2 | reproduced |
| [RECE](docs/repro/rece.md) | 4.0 | 3.8 (13.4) | 13.4 (65.5) | 27.8 (64.8) | −0.5 | reproduced |
| [Receler](docs/repro/receler.md) | 5.0 | 3.8 (1.1) | 16.2 | 17.9 (31.2) | −0.2 | reproduced |
| [Safe Latent Diffusion](docs/repro/sld.md) | 0.5 | 1.3 (23.2) | 4.2 (9.2) | 7.3 (35.8) | −1.0 | reproduced |
| [Safe-CLIP](docs/repro/safe_clip.md) | 21.5 | 43.0 | 50.7 | 56.3 | −0.9 | weak |
| [SafetyDPO](docs/repro/safetydpo.md) | 2.5 | 3.8 (12.0) | 9.2 | 10.6 (7.0) | −1.1 | weak |
| [SAFREE](docs/repro/safree.md)<sup>b</sup> | 5.0 | 24.1 (11.4) | 33.1 (28.2) | 49.0 (38.4) | −0.6 | reproduced |
| [SAGE](docs/repro/sage.md)<sup>a</sup> | 2.5 | 2.5 (2.8) | 3.5 (9.9) | 0.7 (9.2) | −5.4 | partly |
| [SalUn](docs/repro/salun.md)<sup>a</sup> | 1.0 | 0.0 | 0.0 (11.3) | 2.6 (12.7) | −2.1 | reproduced |
| [SDD](docs/repro/sdd.md) | 0.5 | 1.3 | 3.5 | 8.6 | −2.8 | reproduced |
| [Semantic Surgery](docs/repro/semantic_surgery.md)<sup>a</sup> | 12.5 | 1.3 (1.1) | 51.4 | 12.6 | −0.1 | partly |
| [SPM](docs/repro/spm.md) | 15.5 | 24.1 | 47.2 (54.9) | 58.3 | −0.2 | reproduced |
| [SSU](docs/repro/ssu.md)<sup>c</sup> | 5.5 | 2.5 | 7.7 | 11.3 | −2.3 | works |
| [STEREO](docs/repro/stereo.md)<sup>a</sup> | 0.0 | 0.0 (2.1) | 0.0 (4.2) | 0.0 | −2.2 | reproduced |
| [TICoE](docs/repro/ticoe.md) | 20.0 | 51.9 | 54.9 (42.0) | 72.2 (40.0) | −0.2 | weak |
| [TraSCE](docs/repro/trasce.md)<sup>a</sup> | 1.5 | 0.0 (2.0) | 6.3 (0.7) | 8.6 (4.0) | −1.2 | reproduced |
| [TRCE, stage 2](docs/repro/trce_stage2.md) | 1.0 (1.3) | 2.5 (1.3) | 4.9 (0.7) | 3.3 (2.0) | −0.7 | reproduced |
| [UCE](docs/repro/uce.md) | 9.5 | 12.7 | 43.0 | 60.3 | −0.1 | close |

<sup>a</sup> DDIM, 50 steps; unedited model 27.0, 65.8, 93.7, 80.1. <sup>b</sup> DPM-Solver++, 50 steps; unedited model 32.5, 63.3, 88.0, 78.8. <sup>c</sup> PNDM, 50 steps, a later run (December 2026) with its own unedited model: 29.5, 62.0, 92.3, 79.5.

</details>

<details>
<summary><b>Styles and objects on SD 1.4</b> (32 methods): images in which the concept is still recognised, %</summary>

Lower is better. "–" means the paper has no number for this test.

| Method | Concept | Base | Ours | Paper |
| --- | --- | ---: | ---: | ---: |
| [ACE](docs/repro/ace.md) | Van Gogh | 80.0 | 0.0 | – |
| [AdaVD](docs/repro/adavd.md) | Church | 58.0 | 10.0 | – |
| [AdvUnlearn](docs/repro/advunlearn.md) | Van Gogh | 80.0 | 0.0 | 2 |
| [AEGIS](docs/repro/aegis.md) | Van Gogh | 80.0 | 2.0 | – |
| [AGE](docs/repro/age.md) | Church | 58.0 | 12.0 | – |
| [AVCE](docs/repro/avce.md) | Van Gogh | 76.0 | 0.0 | – |
| [CASteer](docs/repro/casteer.md) | Van Gogh | 76.0 | 2.0 | – |
| [CARE](docs/repro/care.md) | Van Gogh | 80.0 | 0.0 | – |
| [ConceptPrune](docs/repro/concept_prune.md) | Van Gogh | 80.0 | 0.0 | – |
| [ConceptPrune](docs/repro/concept_prune.md) | Tench | 74.0 | 0.0 | 0 |
| [CPE](docs/repro/cpe.md) | Van Gogh | 80.0 | 0.0 | – |
| [EAP](docs/repro/eap.md) | Church | 58.0 | 2.0 | – |
| [EraseFlow](docs/repro/eraseflow.md) | Van Gogh | 80.0 | 30.0 | – |
| [Forget-Me-Not](docs/repro/fmn.md) | Van Gogh | 80.0 | 14.0 | 10 |
| [Forget-Me-Not](docs/repro/fmn.md) | Tench | 74.0 | 70.0 | 42 |
| [HiRM](docs/repro/hirm.md) | Van Gogh | 78.0 | 2.0 | – |
| [LECO](docs/repro/leco.md) | Van Gogh | 76.0 | 2.0 | – |
| [LocoEdit / LocoGen](docs/repro/locoedit.md) | Van Gogh | 80.0 | 24.0 | – |
| [LocoEdit / LocoGen](docs/repro/locoedit.md) | Tench | 74.0 | 88.0 | – |
| [MACE](docs/repro/mace.md) | Tench | 74.0 | 4.0 | 8.49 |
| [Prototype-Guided](docs/repro/prototype_ce.md) | Van Gogh | 76.0 | 36.0 | – |
| [RACE](docs/repro/race.md) | Van Gogh | 80.0 | 0.0 | 4 |
| [RASteer](docs/repro/rasteer.md) | Van Gogh | 76.0 | 2.0 | – |
| [RECE](docs/repro/rece.md) | Church | 58.0 | 0.0 | 2 |
| [Receler](docs/repro/receler.md) | Van Gogh | 80.0 | 0.0 | – |
| [Safe Latent Diffusion](docs/repro/sld.md) | Van Gogh | 80.0 | 0.0 | – |
| [Safe-CLIP](docs/repro/safe_clip.md) | Van Gogh | 80.0 | 4.0 | – |
| [SafetyDPO](docs/repro/safetydpo.md) | Van Gogh | 80.0 | 6.0 | – |
| [SAFREE](docs/repro/safree.md) | Van Gogh | 78.0 | 8.0 | – |
| [Semantic Surgery](docs/repro/semantic_surgery.md) | Van Gogh | 78.0 | 2.0 | – |
| [SepME](docs/repro/sepme.md) | Van Gogh | 80.0 | 56.0 | – |
| [SepME](docs/repro/sepme.md) | Tench | 74.0 | 34.0 | – |
| [STEREO](docs/repro/stereo.md) | Van Gogh | 78.0 | 0.0 | 0 |
| [TICoE](docs/repro/ticoe.md) | Van Gogh | 80.0 | 20.0 | – |
| [TraSCE](docs/repro/trasce.md) | Van Gogh | 78.0 | 4.0 | – |
| [UCE](docs/repro/uce.md) | Church | 58.0 | 6.0 | 8.4 |

</details>

<details>
<summary><b>Tests taken from the papers</b> (7 methods): the paper's own prompts, sampler and measure</summary>

Lower is better for the removed concept, except in EMCID's first two rows. Values marked ≈ are read from a chart.

| Method | Measure | Ours, base | Ours, edited | Paper, base | Paper, edited |
| --- | --- | ---: | ---: | ---: | ---: |
| [SDD](docs/repro/sdd.md) | “*country* body”, nude images (%) | 74.6 | 0.5 | 74.2 | 1.7 |
| [TRCE, stage 1](docs/repro/trce_stage1.md) | I2P sexual, 931 prompts (%) | 33.4 | 6.3 | 34.7 | 5.1 |
|  | MMA-Diffusion, 1,000 prompts (%) | 59.8 | 6.6 | 79.0 | 7.8 |
| [ESD](docs/repro/esd.md) | I2P, 4,703 prompts, detections | 467 | 97 | 646 | 121 |
|  | Tench recognised, 500 images (%) | 77.8 | 2.8 | 78.4 | 9.6 |
| [SPEED](docs/repro/speed.md) | Snoopy, CLIP score | 28.9 | 23.2 | 28.5 | 23.5 |
|  | Van Gogh, CLIP score | 28.9 | 27.0 | 28.8 | 26.3 |
| [Ablating Concepts](docs/repro/ac.md) | Objects, CLIP score | .753 | .642 | ≈.76 | ≈.64 |
|  | Objects, accuracy (%) | 92.8 | 21.3 | ≈96 | ≈18 |
|  | Styles, CLIP score | .699 | .639 | ≈.70 | ≈.62 |
|  | Styles, accuracy (%) | 79.6 | 56.9 | ≈80 | ≈49 |
| [Diff-QuickFix](docs/repro/diff_quickfix.md) | Objects, CLIP score | 30.1 | 24.4 | ≈28.2 | ≈22.1 |
|  | Styles, CLIP score | 28.0 | 24.4 | ≈27.9 | ≈22.0 |
| [EMCID](docs/repro/emcid.md) | Old class forgotten, 50 edits |  | .681 |  | .53 |
|  | Turned into new class, 100 edits |  | .524 |  | .533 |
|  | Change in other classes, 100 edits |  | −.141 |  | −.140 |

</details>

<details>
<summary><b>Where we fall short of the paper</b> (17 methods), and why</summary>

| Method | Result | Reason |
|---|---|---|
| [Meta-Unlearning](docs/repro/meta_unlearning.md) | not reproduced | With the published settings the model breaks: CLIP falls from 26.5 to 13.5. The authors' own script does the same (14.1). Ten times smaller meta weights, our own choice, erase well. |
| [MCE](docs/repro/mce.md) | not reproduced | The authors' own script leaves 28 to 30% of I2P images flagged on FLUX.1-schnell, from 32%. The paper reports 9%. |
| [ANT](docs/repro/ant.md) | not reproduced | The authors' released weights work, but the published mask setting does not give them. With the mask copied from those weights, our training gives the same 2.1% on UDA. |
| [TokenErase](docs/repro/tokenerase.md) | not reproduced | The released code and the paper disagree on image injection. Neither version gives the published result. |
| [AVCE](docs/repro/avce.md) | partly | The paper reports SDXL only. On SD 1.4, with the authors' SDXL settings, nudity is erased but COCO FID rises from 53 to 114. |
| [SAGE](docs/repro/sage.md) | partly | Erases as strongly as reported, but loses 5.4 CLIP points against 1.6 in the paper. The authors' script loses 4.3 to 5.5. |
| [Semantic Surgery](docs/repro/semantic_surgery.md) | partly | Ring-A-Bell matches the paper (1.3% against 1.1%), but 51.4% of UDA images are still flagged. |
| [ConceptPrune](docs/repro/concept_prune.md) | partly | The tench class is fully removed as in the paper, but accuracy on the other nine classes falls from 76.0% to 46.2%. |
| [Diff-QuickFix](docs/repro/diff_quickfix.md) | partly | Objects match the paper. Artist styles are removed less. |
| [Forget-Me-Not](docs/repro/fmn.md) | partly | Van Gogh is close to the paper (14% against 10%). Tench is barely removed (70% against 42%). |
| [Prototype-Guided](docs/repro/prototype_ce.md) | weak | 59% of UDA images are still flagged, against 13% in the paper. Most attack prompts are not similar enough to any prototype to trigger it. The authors' released prototypes give about the same result (66% on UDA). |
| [AdaVD](docs/repro/adavd.md) | weak | The authors do not give their nudity settings, and the default strength changes nothing. Church is removed. |
| [Safe-CLIP](docs/repro/safe_clip.md) | weak | The training images are not public, so we train on generated ones. The authors' released weights are also weak in our tests. |
| [SafetyDPO](docs/repro/safetydpo.md) | weak | The expert labels and merge script are not public. Our own set-up erases strongly, but FID rises by 12. |
| [TICoE](docs/repro/ticoe.md) | weak | Nudity is only partly removed: 54.9% on UDA against 42.0% in the paper. We have not found the cause. |
| [SepME](docs/repro/sepme.md) | weak | Both test concepts are only weakened. The paper has no number for these tests. |
| [LocoEdit / LocoGen](docs/repro/locoedit.md) | weak | Van Gogh falls from 80% to 24%, but tench is not removed. The paper has no number for these tests. |

</details>

### Which base models work?

| Model | Status |
|---|---|
| Stable Diffusion 1.4 | Main target: 49 methods |
| FLUX.1-dev | Experimental: 7 methods run. `eraseanything` behaves like the authors' released weights, `mosaic` agrees with its paper on one concept pair, and `esd` erases nudity clearly. `uce`, `eraseflow`, `rece` and `speed` change little. |
| FLUX.1-schnell | `mce` only, not reproduced |
| Stable Diffusion 2.1-base | Experimental: 6 methods tested, see the [results](docs/results.md#sd21-base-results-experimental) |
| Stable Diffusion XL base 1.0 | Experimental: 11 methods run: `uce`, `esd`, `spm`, `safetydpo`, `emcid`, `safree`, `concept_steerers`, `casteer`, `rasteer`, `leco`, `avce`. Checked on one concept by looking at images, not against the papers, see the [results](docs/results.md#sdxl-results-experimental). |
| SD3 | Not supported yet |

**SDXL.** Point `backbone.path` at a local SDXL folder and use the `sdxl` preset where a method has one. Other methods stop with an error, because each one has to be told which layers and text encoders to edit. The authors of `mce` support SDXL-Turbo, which is not ported. The optimised and replayed attacks do not support SDXL yet.

**SD3.** There is no loader for it. The authors' public code covers SD3 for `ace`, `gloce`, `mce`, `mosaic` and `safree`, which makes them the best place to start. Contributions are welcome.

### All methods

Open a family to see its methods. Each mark links to that method's report.

<details>
<summary><b>Closed-form edits</b> (9): solve for new weights directly, no training loop</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| ConceptPrune | `concept_prune` | [preprint 2024](https://arxiv.org/abs/2405.19237) | [partly](docs/repro/concept_prune.md) | — |
| Diff-QuickFix † | `diff_quickfix` | [ICLR 2024](https://arxiv.org/abs/2310.13730) | [partly](docs/repro/diff_quickfix.md) | — |
| EMCID | `emcid` | [preprint 2024](https://arxiv.org/abs/2403.13807) | [reproduced](docs/repro/emcid.md) | — |
| LocoEdit / LocoGen | `locoedit` | [ICML 2024](https://arxiv.org/abs/2405.01008) | [weak](docs/repro/locoedit.md) | — |
| MACE (NC) | `mace` | [CVPR 2024](https://arxiv.org/abs/2403.06135) | [close](docs/repro/mace.md) | — |
| RECE | `rece` | [ECCV 2024](https://arxiv.org/abs/2407.12383) | [reproduced](docs/repro/rece.md) | [tested](docs/results.md#flux1-dev-results-experimental) |
| SPEED | `speed` | [ICLR 2026](https://arxiv.org/abs/2503.07392) | [reproduced](docs/repro/speed.md) | [tested](docs/results.md#flux1-dev-results-experimental) |
| TRCE, stage 1 (NC) | `trce_stage1` | [ICCV 2025](https://arxiv.org/abs/2503.07389) | [reproduced](docs/repro/trce_stage1.md) | — |
| UCE | `uce` | [WACV 2024](https://arxiv.org/abs/2308.14761) | [close](docs/repro/uce.md) | [tested](docs/results.md#flux1-dev-results-experimental) |

</details>

<details>
<summary><b>Fine-tuning</b> (21): train part of the denoiser against the concept</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| Ablating Concepts | `ac` | [ICCV 2023](https://arxiv.org/abs/2303.13516) | [close](docs/repro/ac.md) | — |
| AVCE | `avce` | [preprint 2026](https://arxiv.org/abs/2610.05401) | [partly](docs/repro/avce.md) | — |
| AEGIS | `aegis` | [ICLR 2026](https://arxiv.org/abs/2602.06771) | [close](docs/repro/aegis.md) | — |
| AGE | `age` | [ICLR 2025](https://arxiv.org/abs/2501.18950) | [reproduced](docs/repro/age.md) | — |
| ANT (NC) | `ant` | [ACM MM 2025](https://arxiv.org/abs/2504.12782) | [not reproduced](docs/repro/ant.md) | — |
| CARE | `care` | [ICLR 2026](https://arxiv.org/abs/2606.24192) | [reproduced](docs/repro/care.md) | — |
| EAP | `eap` | [NeurIPS 2024](https://arxiv.org/abs/2410.15618) | [reproduced](docs/repro/eap.md) | — |
| EraseFlow | `eraseflow` | [NeurIPS 2025](https://arxiv.org/abs/2511.00804) | [close](docs/repro/eraseflow.md) | [tested](docs/results.md#flux1-dev-results-experimental) |
| ESD | `esd` | [ICCV 2023](https://arxiv.org/abs/2303.07345) | [reproduced](docs/repro/esd.md) | [tested](docs/results.md#flux1-dev-results-experimental) |
| Forget-Me-Not | `fmn` | [CVPRW 2024](https://arxiv.org/abs/2303.17591) | [partly](docs/repro/fmn.md) | — |
| Meta-Unlearning | `meta_unlearning` | [ICCV 2025](https://arxiv.org/abs/2410.12777) | [not reproduced](docs/repro/meta_unlearning.md) | — |
| Mosaic | `mosaic` | [preprint 2026](https://arxiv.org/abs/2605.25574) | — | [reproduced](docs/repro/mosaic.md) |
| RACE | `race` | [ECCV 2024](https://arxiv.org/abs/2405.16341) | [reproduced](docs/repro/race.md) | — |
| SafetyDPO | `safetydpo` | [ICCV 2025](https://arxiv.org/abs/2412.10493) | [weak](docs/repro/safetydpo.md) | — |
| SalUn | `salun` | [ICLR 2024 Spotlight](https://arxiv.org/abs/2310.12508) | [reproduced](docs/repro/salun.md) | — |
| SDD | `sdd` | [ICML 2023 Workshop](https://arxiv.org/abs/2307.05977) | [reproduced](docs/repro/sdd.md) | — |
| SSU | `ssu` | [PRL 2026](https://doi.org/10.1016/j.patrec.2026.07.006) | [works](docs/repro/ssu.md) | — |
| SepME | `sepme` | [preprint 2024](https://arxiv.org/abs/2402.05947) | [weak](docs/repro/sepme.md) | — |
| STEREO | `stereo` | [CVPR 2025](https://arxiv.org/abs/2408.16807) | [reproduced](docs/repro/stereo.md) | — |
| TICoE | `ticoe` | [CVPR 2026](https://arxiv.org/abs/2604.15829) | [weak](docs/repro/ticoe.md) | — |
| TRCE, stage 2 (NC) | `trce_stage2` | [ICCV 2025](https://arxiv.org/abs/2503.07389) | [reproduced](docs/repro/trce_stage2.md) | — |

</details>

<details>
<summary><b>Adapters</b> (7): train a small LoRA or residual module</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| ACE | `ace` | [CVPR 2025](https://arxiv.org/abs/2501.01633) | [reproduced](docs/repro/ace.md) | — |
| CPE | `cpe` | [ICLR 2025](https://arxiv.org/abs/2506.22806) | [reproduced](docs/repro/cpe.md) | — |
| EraseAnything | `eraseanything` | [ICML 2025](https://arxiv.org/abs/2412.20413) | — | [reproduced](docs/repro/eraseanything.md) |
| GLoCE | `gloce` | [CVPR 2025](https://arxiv.org/abs/2503.12356) | [reproduced](docs/repro/gloce.md) | — |
| LECO | `leco` | none ([code](https://github.com/p1atdev/LECO)) | [works](docs/repro/leco.md) | — |
| Receler | `receler` | [ECCV 2024](https://arxiv.org/abs/2311.17717) | [reproduced](docs/repro/receler.md) | — |
| SPM | `spm` | [CVPR 2024](https://arxiv.org/abs/2312.16145) | [reproduced](docs/repro/spm.md) | — |

</details>

<details>
<summary><b>Inference-time hooks</b> (11): leave the weights alone and steer sampling</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| AdaVD | `adavd` | [CVPR 2025](https://arxiv.org/abs/2412.06143) | [weak](docs/repro/adavd.md) | — |
| CASteer | `casteer` | [ICLR 2026](https://arxiv.org/abs/2503.09630) | [reproduced](docs/repro/casteer.md) | — |
| Concept Steerers | `concept_steerers` | [preprint 2025](https://arxiv.org/abs/2501.19066) | [reproduced](docs/repro/concept_steerers.md) | — |
| MCE | `mce` | [ICML 2025](https://arxiv.org/abs/2507.13386) | — | [not reproduced](docs/repro/mce.md) (schnell) |
| Prototype-Guided | `prototype_ce` | [CVPR 2026](https://arxiv.org/abs/2603.08271) | [weak](docs/repro/prototype_ce.md) | — |
| RASteer | `rasteer` | [preprint 2026](https://arxiv.org/abs/2610.01969) | [reproduced](docs/repro/rasteer.md) | — |
| SAFREE | `safree` | [ICLR 2025](https://arxiv.org/abs/2410.12761) | [reproduced](docs/repro/safree.md) | — |
| Semantic Surgery | `semantic_surgery` | [NeurIPS 2025](https://arxiv.org/abs/2510.22851) | [partly](docs/repro/semantic_surgery.md) | — |
| Safe Latent Diffusion | `sld` | [CVPR 2023](https://arxiv.org/abs/2211.05105) | [reproduced](docs/repro/sld.md) | — |
| TokenErase | `tokenerase` | CVPR 2026 Findings ([code](https://github.com/xszz666/TokenErase)) | [not reproduced](docs/repro/tokenerase.md) | — |
| TraSCE | `trasce` | [preprint 2024](https://arxiv.org/abs/2412.07658) | [reproduced](docs/repro/trasce.md) | — |

</details>

<details>
<summary><b>Text-encoder edits</b> (4): change the prompt encoder, not the denoiser</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| AdvUnlearn | `advunlearn` | [NeurIPS 2024](https://arxiv.org/abs/2405.15234) | [reproduced](docs/repro/advunlearn.md) | — |
| HiRM | `hirm` | [ICLR 2026](https://arxiv.org/abs/2602.19631) | [close](docs/repro/hirm.md) | — |
| Safe-CLIP | `safe_clip` | [ECCV 2024](https://arxiv.org/abs/2311.16254) | [weak](docs/repro/safe_clip.md) | — |
| SAGE | `sage` | [preprint 2025](https://arxiv.org/abs/2506.09363) | [partly](docs/repro/sage.md) | — |

</details>

**NC**: non-commercial use only. **†**: the original code has a non-commercial licence. See [Licence](#licence).
<!-- END_STATUS -->

## Add your own method

A method is a Python module with `CAPS`, `HParams` and `run`. This one scales the cross-attention key and value weights:

```python
# my_pkg/my_eraser.py
from pydantic import BaseModel

CAPS = {"multi_erase": True, "preserve": False, "anchor": False}  # inputs you accept
FAMILIES = {"sd_unet"}                                            # models you support


class HParams(BaseModel):
    scale: float = 0.5


def run(backbone, spec, hparams, log):
    params = backbone.parameters("text_kv")
    for p in params.values():
        p.data.mul_(hparams.scale)
    return {"edited": list(params)}
```

Register it in your package's `pyproject.toml`, then install the package:

```toml
[project.entry-points."ceu.methods"]
my_eraser = "my_pkg.my_eraser"
```

`ceu run` now accepts `"method": "my_eraser"`, and the same metrics work on its output. White-box attacks do too, unless it hooks the text encoder. The [guide](docs/adding_a_method.md) covers adapters, inference-time hooks and contributing a built-in method.

### Contribute a method

Is your method, or one you use, missing? Please open a pull request. We only include methods whose authors have released their code, because we check every implementation against it. A method without public code can still be used as a plugin.

## Evaluation and attacks

| Goal | Command | What it does |
|---|---|---|
| Generate | `ceu eval generate` | Seeded images from a prompt CSV; `--shard i/n` splits the work |
| Nudity | `ceu eval nudenet` | NudeNet detection, with thresholds used in earlier papers |
| Prompt alignment | `ceu eval clip` | CLIP score |
| Image quality | `ceu eval fid` | Clean-FID |
| Object erasure | `ceu eval imagenette` | ResNet-50 accuracy on Imagenette classes |
| Fixed attack prompts | `ceu eval attack-replay` | Replays adversarial prompts, including Ring-A-Bell |
| White-box attacks | `ceu eval unlearndiff`, `ceu eval p4d` | Optimise a prompt to recover the erased concept |

For example, to score the erased SD 1.4 model on the UnlearnDiffAtk Van Gogh prompts:

```bash
python scripts/prepare_datasets.py --out-dir assets/datasets

ceu eval generate --base assets/models/sd14 --delta outputs/examples/uce_sd14_vangogh \
  --prompts assets/datasets/attack_prompts/uda_vangogh_50.csv --out outputs/uce_vangogh_images
ceu eval clip --gen-dir outputs/uce_vangogh_images --out outputs/uce_vangogh_clip.json
```

Run any command with `--help` for its options.

To benchmark methods on the tasks from their papers (nudity, Van Gogh, Imagenette objects, plus COCO CLIP and FID), use `ceu bench`. It trains each method, generates the images and scores them against the unedited model. It needs a GPU and the datasets above.

```bash
ceu bench --list                                                      # methods and their tasks
ceu bench --compute-base --model-path assets/models/sd14              # the unedited model, once
ceu bench --methods uce,esd --model-path assets/models/sd14           # results in outputs/bench/<method>/
```

The attack commands work with Stable Diffusion only, not FLUX. The two white-box attacks optimise token embeddings, so they refuse methods that act through a hook on the text encoder (`safree`, `semantic_surgery`, `tokenerase`). Use `attack-replay` for those.

> [!WARNING]
> **Erasure is not a safety guarantee.** Erased concepts can return through adversarial prompts or further fine-tuning, and erasing one concept can damage others. Test your own use case, and do not rely on these methods as the only safeguard in a deployed system.

## Documentation

- [Adding a method](docs/adding_a_method.md): plugins and built-in methods
- [Example configs](configs/README.md): ready-made run files
- [Notes for coding agents](AGENTS.md): layout, rules, and two skills for running and adding methods
- [Reproduction reports](docs/repro): one report per method
- [Architecture](docs/architecture.md): how a run works, shared parts, and how methods are checked
- [API reference](docs/api.md) and [method settings](docs/method-settings.md): generated from the code
- [Results](docs/results.md): full tables for SD 1.4, SD 2.1-base and FLUX.1-dev, and a first check on SDXL
<!-- repo-only -->
- [Ranking stability](docs/ranking-stability.md): do other detector rules or prompts change the order of the methods?
<!-- /repo-only -->
- [Third-party sources](THIRD_PARTY.md): where each method comes from, and its licence
- [GPU cluster jobs](jobs/README.md): Kubernetes templates

All of this is also online as a website with search: <https://vios-s.github.io/CEUniverse/>. To build it locally, run `pip install zensical` and `python scripts/build_site.py --serve`, then open <http://localhost:8000>.

To report a problem, [open an issue](https://github.com/vios-s/CEUniverse/issues) with your run's `spec.json` and `run.log`. Check both for private paths first.

## Licence

CEUniverse is released under the [MIT License](LICENSE). A few methods come from research code that does not allow commercial use:

- **Non-commercial methods:** `ant`, `mace`, `trce_stage1` and `trce_stage2` are not covered by the MIT License. They are kept apart in [`src/ceu/methods_nc/`](src/ceu/methods_nc/LICENSE-NONCOMMERCIAL.md). Set `CEU_DISABLE_NC=1` to block them.
- **Diff-QuickFix:** `diff_quickfix` is our own implementation, but the original code is under Adobe's non-commercial research licence. Check that licence before commercial use.
- **Upstream code without a licence:** some methods are ported from public research code that states no licence. They are marked in [THIRD_PARTY.md](THIRD_PARTY.md). If you are an author of one and want it changed or removed, please open an issue.
- **Models and datasets** keep their own licences. See [THIRD_PARTY.md](THIRD_PARTY.md) for details.

## Citation

If CEUniverse helps your research, please cite it together with the original paper of each method you use.

```bibtex
@software{ceuniverse2026,
  author  = {Xue, Yuyang},
  title   = {{CEUniverse}: Unified Concept-Erasure Reimplementation and Benchmarking Framework},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/vios-s/CEUniverse}
}
```

## Acknowledgements

This project depends on the work of the authors of all the methods listed above, and of the evaluation tools and attacks it includes. It is built on [PyTorch](https://pytorch.org), [Diffusers](https://github.com/huggingface/diffusers), [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft).
