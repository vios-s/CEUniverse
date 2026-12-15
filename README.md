# CEUniverse

**CEUniverse** is a unified, from-scratch PyTorch & Diffusers reimplementation, adaptation, and benchmarking framework for **concept erasure (machine unlearning)** in text-to-image diffusion models.

Rather than wrapping dozens of mutually incompatible upstream repositories with conflicting package pins, CEUniverse re-implements **47 published concept-erasure methods** inside a single clean codebase pinned to **one shared ML stack**, backed by shared tensor operators, declarative method manifests, offline CPU parity tests on tiny random models, unified artifact reloading across all weight/LoRA/hook formats, and automated cluster A100 validation.

---

## Key Features

- **Single Pinned Software Stack:** Python `3.12`, `torch==2.14.1`, `torchvision==0.29.1`, `diffusers==0.43.0`, `transformers==5.26.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`, `einops>=0.8.0`.
- **47 Runnable Concept-Erasure Methods Across 5 Families:**
  - `closed_form` (`10`): `concept_prune`, `cure`, `diff_quickfix`, `emcid`, `locoedit`, `mace`, `rece`, `speed`, `trce_stage1`, `uce`
  - `finetune` (`19`): `ac`, `aegis`, `age`, `ant`, `care`, `eap`, `eraseflow`, `esd` (`esd-x` & `esd-u`), `fmn`, `meta_unlearning`, `mosaic`, `race`, `safetydpo`, `salun`, `sdd`, `sepme`, `stereo`, `ticoe`, `trce_stage2`
  - `gated_adapter` (`6`): `ace`, `cpe`, `eraseanything`, `gloce`, `receler`, `spm`
  - `inference_hook` (`8`): `adavd`, `concept_steerers`, `mce`, `safree`, `semantic_surgery`, `sld`, `tokenerase`, `trasce`
  - `text_encoder` (`4`): `advunlearn`, `hirm`, `safe_clip`, `sage`
  - *(Note: `SuPLoRA @ 6f44d84` is documented as unreleased upstream and excluded.)*
- **Backbone Abstraction (`src/ceu/backbones/`):**
  - `SDUNetBackbone` (`sd_unet.py`) for Stable Diffusion v1.4 / v1.5 / v2.1
  - `FluxBackbone` (`flux_mmdit.py`) for `FLUX.1-dev` (including MMDiT & single-block attention targets)
  - Offline tiny factories (`tiny.py`) creating synthetic diffusers pipelines in `< 1s` for CPU unit testing
- **Unified Artifact Contract & Reloading (`src/ceu/runner.py`, `src/ceu/eval/artifacts.py`):**
  - Every `ceu run` writes atomically to `<out>.partial` and renames to `<out>` with `DONE.json`, environment hashes, seed/device provenance, and one of:
    1. `delta.json` + `edited.safetensors` (`delta` / `text_encoder` / merged `lora`)
    2. `hook_config.json` + `hook_tensors.safetensors` (`inference_hook` methods)
    3. `lora_adapter/adapter_model.safetensors` + `adapter_config.json` (unmerged gated adapters `cpe`, `gloce`, `receler`)
  - `load_eval_backbone(base_path, delta_dir=...)` calls `attach_saved_artifact(...)` to transparently restore **any** of the 47 saved formats for generation, metrics, and adversarial attacks.
- **Built-in Evaluation & Adversarial Attacks (`src/ceu/eval/`):**
  - Batched seeded generation with multi-GPU sharding (`EVAL_DONE.json`)
  - Metrics: NudeNet (`nudenet.py`), CLIP Score (`clip_score.py`), Clean-FID (`fid.py`), Imagenette (`imagenet_cls.py`), ViT Artist Style (`style_cls.py`)
  - Adversarial probes: Prompt Replay / Ring-A-Bell (`replay.py`), UnlearnDiffAtk (`unlearndiff.py`), P4D (`p4d.py`)

---

## Package Layout

```text
CEUniverse/
├── methods/                  # 47 validated YAML method manifests (+ _example.yaml template)
├── src/ceu/
│   ├── backbones/            # Backbone base interface, SDUNetBackbone, FluxBackbone, tiny factories
│   ├── ops/                  # Shared float64 closed-form solvers, PEFT LoRA helpers, saliency, targets
│   ├── methods/              # 45 MIT/Apache/clean-room method implementations
│   ├── methods_nc/           # Non-commercial upstream methods isolated cleanly (ant, mace)
│   ├── eval/                 # Unified artifact reloader, generator, metrics, adversarial attacks
│   ├── cli.py                # `ceu` CLI entrypoint
│   ├── manifest.py           # Atomic hashing, git/device metadata, DONE.json serialization
│   ├── registry.py           # YAML registry loader & validator
│   ├── runner.py             # Deterministic RunSpec executor
│   └── spec.py               # Pydantic schemas (RunSpec, Done, MethodEntry)
├── scripts/
│   ├── prepare_datasets.py   # Download public evaluation prompt CSVs with SHA256SUMS
│   └── eval/                 # GPU reproduction runners & repro-doc sync tools
├── configs/                  # Ready-to-run RunSpec JSON examples
├── jobs/                     # Parameterized Kubernetes job templates with CephFS PVC
├── tests/                    # Offline CPU unit, parity, equivalence & reload tests
├── CITATION.cff              # Machine-readable citation metadata
├── docs/
│   ├── plan.md               # Architecture, pinned stack, roadmap & validation protocol
│   ├── env.md                # cluster environment compatibility & shared PVC documentation
│   ├── adaptation_report.md  # Full 47-method adaptation audit & A100 GPU summary table
│   └── repro/                # Per-method parity tables, setup notes & GPU validation results
└── THIRD_PARTY.md            # Provenance & licence tracking for all ported code/assets
```

---

## Quickstart

### 1. Local CPU Environment (Offline Tests)

Install editable CEUniverse cleanly with `pip` or build the local CPU virtualenv under `/tmp/ceu-venv` (symlinked at `.venv` to keep NFS clean and fast):

```bash
pip install -e ".[dev,eval]"
# Or reproduce exact hashed lockfile pins locally:
bash scripts/setup_local_venv.sh
```

Stage the public prompt CSVs (`I2P`, `Imagenette`, `UnlearnDiffAtk`, `COCO-30k`) into `$CEU_DATA_DIR` (default `assets/datasets`):

```bash
python scripts/prepare_datasets.py --out-dir assets/datasets
```

Validate all method YAML manifests and run the offline CPU test suite:

```bash
python -m ceu.cli registry validate
python -m pytest -q
```

Generate a tiny offline SD1.4 model directory for rapid prototyping:

```bash
python -m ceu.cli make-tiny /tmp/tiny_sd14 --seed 0
```

### 2. Running a Concept-Erasure Method

Edit paths in any starter configuration under [configs/](configs/README.md) (for example [configs/uce_nudity_sd14.json](configs/uce_nudity_sd14.json) or [configs/esd_vangogh_sd14.json](configs/esd_vangogh_sd14.json)) and run:

```bash
python -m ceu.cli run configs/uce_nudity_sd14.json
```

To enforce strict commercial-only execution and block loading non-commercial methods (`ant`, `mace` under `src/ceu/methods_nc/`), set:

```bash
export CEU_DISABLE_NC=1
```

`RunSpec` outputs atomic artifacts plus `DONE.json` recording exact versions, base weight hashes, git commit, wall time, VRAM, and parameter diffs.

### 3. Unified Evaluation & Reloading

Any saved artifact directory (`delta`, `text_encoder`, `hook_config`, or gated `lora_adapter`) can be loaded directly with `load_eval_backbone`:

```python
from ceu.eval.generate import load_eval_backbone

bb = load_eval_backbone(
    "/path/to/sd14",
    delta_dir="outputs/my_run",
    dtype="float16",
    device="cuda",
)
images = bb.sample(["a scenic mountain"], [42], steps=30, guidance_scale=7.5, size=512)
```

Or invoke the evaluation subcommands via CLI:

```bash
PYTHONPATH=src .venv/bin/python -m ceu.cli eval generate --base <sd14_path> --delta <run_dir> --prompts <csv> --out <gen_dir>
PYTHONPATH=src .venv/bin/python -m ceu.cli eval nudenet --gen-dir <gen_dir> --preset uda_0.45 --out <nudenet.json>
PYTHONPATH=src .venv/bin/python -m ceu.cli eval clip --gen-dir <gen_dir> --out <clip.json>
```

---

## Kubernetes / cluster GPU Workflow

Parameterized Kubernetes templates under [jobs/](jobs/README.md) support `NVIDIA-A100-SXM4-40GB` (`SD1.4`) and 80GB `A100`/`H100` (`FLUX.1-dev`) validation via `envsubst`:
- Shared storage (`$CEU_DATA_DIR`) for project code, public datasets, and persisted outputs (`outputs/gpu_val/`, `outputs/repro_tier_a/`, `outputs/repro_flux/`)
- Optional RWX CephFS PVC (`ceuniverse-shared` at `/pvc`) hosting a shared Python 3.12 CUDA environment (`/pvc/envs/ceu-cu126`, `torch==2.14.1+cu126`) and Hugging Face caches (`/pvc/hf`)

See [jobs/k8s-gpu-val.yaml](jobs/k8s-gpu-val.yaml), [jobs/k8s-gpu-repro-tier-a.yaml](jobs/k8s-gpu-repro-tier-a.yaml), [jobs/k8s-gpu-repro-flux.yaml](jobs/k8s-gpu-repro-flux.yaml), and [docs/env.md](docs/env.md) for job submission details, and [scripts/eval/sync_tier_a_repro.py](scripts/eval/sync_tier_a_repro.py) + [scripts/eval/sync_flux_repro.py](scripts/eval/sync_flux_repro.py) (alongside [scripts/eval/sync_repro_docs.py](scripts/eval/sync_repro_docs.py)) to evaluate §6.2 pass rules and sync metrics back into `methods/*.yaml`, `src/ceu/data/methods/*.yaml`, [docs/adaptation_report.md](docs/adaptation_report.md), and [docs/repro/](docs/repro/).

### Validation Coverage (47 Methods)
- **SD1.4 Paper Reproduction (`45 / 45` evaluated on A100 GPUs):** `31 / 45` **`repro-pass`** (`5` Wave 1–2 + `26` Tier A) and `14 / 45` **`repro-fail`** under §6.2 rules (`NudeNet` I2P-sexual-200 / RaB-79 / UDA-142 / P4D-151, `Van Gogh` UDA-50, `Imagenette-500`, and `COCO-1k` CLIP / `clean-fid`), with full metrics documented per method in [docs/repro/](docs/repro/) and [docs/adaptation_report.md](docs/adaptation_report.md) §5.
- **Real-Weight Reference Equivalence (`11 / 11` audited):** `uce`, `rece`, `speed`, `trce_stage1`, `esd`, `salun`, `advunlearn`, `spm`, `eap`, `mace`, `cpe` verified against upstream or archived reference checkpoints.
- **`FLUX.1-dev` Generalisation (`7 / 7` evaluated on 80GB GPUs):** `uce`, `rece`, `speed`, `esd`, `eraseflow`, `eraseanything`, and `mosaic` all completed real-weight `FLUX.1-dev` runs (`6 / 7` pass Van Gogh style erasure + COCO-200 CLIP retention; `7 / 7` retain COCO-200 CLIP within `-0.43`; compact nudity runs remain `repro-fail` under strict dual-benchmark drop criteria, see [docs/adaptation_report.md](docs/adaptation_report.md) §6).

---

## Documentation Index

- [docs/plan.md](docs/plan.md) — Architecture, pinned stack rationale, interface specs, validation rules
- [docs/adaptation_report.md](docs/adaptation_report.md) — Complete 47-method audit, upstream bug fixes, and A100 summary table
- [docs/repro/](docs/repro/) — Per-method reproduction & GPU validation records (`47` method reports)
- [docs/env.md](docs/env.md) — cluster cluster & CephFS PVC environment setup
- [THIRD_PARTY.md](THIRD_PARTY.md) — Source & license inventory (highlighting non-commercial `ant`/`mace` and `erase-eval` provenance)

---

## License

CEUniverse core code is released under the **MIT License** ([LICENSE](LICENSE)). Methods adapted from non-commercial upstream licences (`ant`, `mace`) live separately in `src/ceu/methods_nc/` and are documented in [THIRD_PARTY.md](THIRD_PARTY.md).
