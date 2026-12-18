---
name: ceu-run
description: Erase a concept from a diffusion model with CEUniverse and evaluate it. Use when asked to remove nudity, an art style, an object or another concept from Stable Diffusion, SDXL or FLUX, to compare erasure methods, or to benchmark a method.
---

# Erase a concept with CEUniverse

## 1. Pick a method

`ceu registry list` prints every method with its family. Read `methods/<id>.yaml` for the backbones it
supports (`primary`, `supported`) and `docs/repro/<id>.md` for how well it reproduces. Prefer methods marked
reproduced in the README's results table.

| Need | Good first choice |
|---|---|
| Fast, no training | `uce`, `speed` (closed form), `safree`, `casteer` (inference hooks) |
| Robust to adversarial prompts | `advunlearn`, `rece`, `stereo` |
| Many concepts at once | `mace`, `speed`, `uce` |

## 2. Write a RunSpec and run it

Copy a file from `configs/`, then set `method`, `backbone.path` (a local diffusers folder), `erase`,
`anchor` and `preserve`. Only fields listed in the method's `CAPS` are accepted. Method settings go in
`hparams`; unknown keys are rejected, so check the method's `HParams` class first.

```bash
ceu run my_spec.json        # writes out_dir/ with DONE.json, spec.json and run.log
```

Test the spec first on a tiny model: `ceu make-tiny /tmp/tiny_sd`, point `backbone.path` there, and use
`"device": "cpu"`.

## 3. Evaluate

```bash
ceu eval generate --base <model> --delta <out_dir> --prompts prompts.csv --out gen/
ceu eval nudenet --gen-dir gen/ --preset uda_0.45 --out nudity.json     # nudity
ceu eval clip --help; ceu eval fid --help                                # quality
ceu eval unlearndiff --help                                              # adversarial attack
```

Always evaluate the unedited model with the same prompts, seeds and sampler, and report both.

## 4. Benchmark on the paper settings

`ceu bench` trains a method on the tasks from its paper and scores nudity, style, objects, COCO CLIP and FID.
It needs a GPU, `pip install -e ".[eval]"` and the datasets in `$CEU_DATA_DIR` (`scripts/prepare_datasets.py`).

```bash
ceu bench --list
ceu bench --compute-base --model-path <sd14> --out-root outputs/bench   # once per model and sampler
ceu bench --methods uce,esd --model-path <sd14> --out-root outputs/bench
```

Results are in `<out-root>/<method>/REPRO_SUMMARY.json`. A method takes from a few minutes to several hours.
