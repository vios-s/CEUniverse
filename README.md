<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="CEUniverse" width="460">
</picture>

**46 concept-erasure methods for text-to-image diffusion models, in one package, on one software stack.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-2563EB)](pyproject.toml)
[![Methods: 46](https://img.shields.io/badge/methods-46-00A583)](#methods-and-status)
[![Core licence: MIT](https://img.shields.io/badge/core_licence-MIT-2EA043)](#licence)
[![Technical report](https://img.shields.io/badge/technical_report-read-555)](paper/report.md)

[Quick start](#quick-start) · [Methods and status](#methods-and-status) · [Add your method](#add-your-own-method) · [Evaluation](#evaluation-and-attacks) · [Docs](#documentation) · [Citation](#citation)

</div>

---

Concept erasure (also called machine unlearning) edits a text-to-image model so that it stops producing a chosen concept, such as an artist's style, an object or nudity, while the rest of the model keeps working.

CEUniverse re-implements 46 published methods behind one interface. You describe a run in a small JSON file, get the same kind of output folder whichever method you choose, and evaluate them with shared prompts, metrics and attacks.

## Why CEUniverse

Most concept-erasure papers ship their own repository, with their own package versions, checkpoint format and evaluation script. Comparing two methods can mean maintaining two environments, and differences in the numbers may come from the setup rather than the method. CEUniverse puts them all on the same setup.

```mermaid
flowchart LR
    S["RunSpec JSON<br/>concept, model, seed"] --> R["ceu run"]
    M["46 built-in methods<br/>+ your plugin"] --> R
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

Python 3.12 is required.

```bash
git clone https://github.com/vios-s/CEUniverse.git
cd CEUniverse
pip install -e ".[eval]"
```

Leave out `[eval]` if you do not need the NudeNet, CLIP-score and FID packages. Exact, hashed versions are in [`requirements/`](requirements): `cpu.lock`, and `cu126.lock` for CUDA 12.6.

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

**Results.** We checked all 46 methods against their papers and the authors' code, and reran every method whose first run had used other settings.

| Mark | Methods | Meaning |
|---|---:|---|
| reproduced | 25 | Agrees with the paper or with the authors' released weights |
| close | 6 | The effect is there, with a moderate gap to the paper |
| partly | 5 | One part agrees with the paper, another does not |
| weak | 6 | Little erasure, or the authors' data or settings are not public |
| not reproduced | 4 | The published settings do not give the published result. For `mce` and `meta_unlearning`, the authors' own training script fails in our tests too |

Our tests are smaller than most papers' and use fixed attack prompts, so treat "reproduced" as agreement within about 5 to 10 points.

| Model | Status |
|---|---|
| Stable Diffusion 1.4 | Main target: 43 methods |
| FLUX.1-dev | Experimental: 7 methods run. `eraseanything` behaves like the authors' released weights, `mosaic` agrees with its paper on one concept pair, and `esd` erases nudity clearly. `uce`, `eraseflow`, `rece` and `speed` change little. |
| FLUX.1-schnell | `mce` only, not reproduced |
| Stable Diffusion 2.1-base | Experimental: 6 methods tested, see the [results](docs/results.md#sd21-base-results-experimental) |
| SDXL, SD3 | Not supported |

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
<summary><b>Fine-tuning</b> (19): train part of the denoiser against the concept</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| Ablating Concepts | `ac` | [ICCV 2023](https://arxiv.org/abs/2303.13516) | [close](docs/repro/ac.md) | — |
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
| SepME | `sepme` | [preprint 2024](https://arxiv.org/abs/2402.05947) | [weak](docs/repro/sepme.md) | — |
| STEREO | `stereo` | [CVPR 2025](https://arxiv.org/abs/2408.16807) | [reproduced](docs/repro/stereo.md) | — |
| TICoE | `ticoe` | [CVPR 2026](https://arxiv.org/abs/2604.15829) | [weak](docs/repro/ticoe.md) | — |
| TRCE, stage 2 (NC) | `trce_stage2` | [ICCV 2025](https://arxiv.org/abs/2503.07389) | [reproduced](docs/repro/trce_stage2.md) | — |

</details>

<details>
<summary><b>Adapters</b> (6): train a small LoRA or residual module</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| ACE | `ace` | [CVPR 2025](https://arxiv.org/abs/2501.01633) | [reproduced](docs/repro/ace.md) | — |
| CPE | `cpe` | [ICLR 2025](https://arxiv.org/abs/2506.22806) | [reproduced](docs/repro/cpe.md) | — |
| EraseAnything | `eraseanything` | [ICML 2025](https://arxiv.org/abs/2412.20413) | — | [reproduced](docs/repro/eraseanything.md) |
| GLoCE | `gloce` | [CVPR 2025](https://arxiv.org/abs/2503.12356) | [reproduced](docs/repro/gloce.md) | — |
| Receler | `receler` | [ECCV 2024](https://arxiv.org/abs/2311.17717) | [reproduced](docs/repro/receler.md) | — |
| SPM | `spm` | [CVPR 2024](https://arxiv.org/abs/2312.16145) | [reproduced](docs/repro/spm.md) | — |

</details>

<details>
<summary><b>Inference-time hooks</b> (8): leave the weights alone and steer sampling</summary>

| Method | `method` id | Paper | SD 1.4 | FLUX.1-dev |
|---|---|---|:---:|:---:|
| AdaVD | `adavd` | [CVPR 2025](https://arxiv.org/abs/2412.06143) | [weak](docs/repro/adavd.md) | — |
| Concept Steerers | `concept_steerers` | [preprint 2025](https://arxiv.org/abs/2501.19066) | [reproduced](docs/repro/concept_steerers.md) | — |
| MCE | `mce` | [ICML 2025](https://arxiv.org/abs/2507.13386) | — | [not reproduced](docs/repro/mce.md) (schnell) |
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

The attack commands work with Stable Diffusion only, not FLUX. The two white-box attacks optimise token embeddings, so they refuse methods that act through a hook on the text encoder (`safree`, `semantic_surgery`, `tokenerase`). Use `attack-replay` for those.

> [!WARNING]
> **Erasure is not a safety guarantee.** Erased concepts can return through adversarial prompts or further fine-tuning, and erasing one concept can damage others. Test your own use case, and do not rely on these methods as the only safeguard in a deployed system.

## Documentation

- [Adding a method](docs/adding_a_method.md): plugins and built-in methods
- [Example configs](configs/README.md): ready-made run files
- [Reproduction reports](docs/repro): one report per method
- [Architecture](docs/architecture.md): how a run works, shared parts, and how methods are checked
- [Results](docs/results.md): full tables for SD 1.4, SD 2.1-base and FLUX.1-dev
- [Ranking stability](docs/ranking-stability.md): do other detector rules or prompts change the order of the methods?
- [Technical report](paper/report.md): the reproduction study as a paper ([LaTeX source](paper/main.tex))
- [Third-party sources](THIRD_PARTY.md): where each method comes from, and its licence
- [GPU cluster jobs](jobs/README.md): Kubernetes templates

To read all of this as a website with search, run `pip install zensical` and `python scripts/build_site.py --serve`, then open <http://localhost:8000>.

To report a problem, [open an issue](https://github.com/vios-s/CEUniverse/issues) with your run's `spec.json` and `run.log`. Check both for private paths first.

## Licence

The core is released under the [MIT License](LICENSE), with these exceptions and notes:

- **Non-commercial methods:** `ant`, `mace`, `trce_stage1` and `trce_stage2` are not covered by the MIT License. They are kept apart in [`src/ceu/methods_nc/`](src/ceu/methods_nc/LICENSE-NONCOMMERCIAL.md). Set `CEU_DISABLE_NC=1` to block them.
- **Diff-QuickFix:** `diff_quickfix` is our own implementation, but the original code is under Adobe's non-commercial research licence. Check that licence before commercial use.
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
