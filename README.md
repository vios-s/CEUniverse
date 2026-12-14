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
│   └── eval/                 # cluster GPU validation runner & repro-doc sync tools
├── jobs/                     # Kubernetes job templates for cluster (`my-namespace`) with CephFS PVC
├── tests/                    # Offline CPU unit, parity, equivalence & reload tests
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

Create the local virtualenv under `/tmp/ceu-venv` (symlinked at `.venv` to keep NFS clean and fast):

```bash
bash scripts/setup_local_venv.sh
```

Validate all method YAML manifests and run the offline CPU test suite:

```bash
PYTHONPATH=src .venv/bin/python -m ceu.cli registry validate
.venv/bin/python -m pytest -q
```

Generate a tiny offline SD1.4 model directory for rapid prototyping:

```bash
PYTHONPATH=src .venv/bin/python -m ceu.cli make-tiny /tmp/tiny_sd14 --seed 0
```

### 2. Running a Concept-Erasure Method

```bash
PYTHONPATH=src .venv/bin/python -m ceu.cli run <run_spec.json>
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

## cluster GPU Workflow

GPU validation runs on cluster (`namespace: my-namespace`, `NVIDIA-A100-SXM4-40GB`) mounting:
- NFS `/data` for project code, shared datasets (`assets/datasets/`), and persisted outputs (`outputs/gpu_val/`, `outputs/repro_tier_a/`)
- RWX CephFS PVC `ceu-shared` at `/pvc` hosting the pre-built `/pvc/envs/ceu-cu126` Python 3.12 CUDA environment (`torch==2.14.1+cu126`) and Hugging Face caches (`/pvc/hf`)

See [jobs/ceu-gpu-val.yaml](jobs/ceu-gpu-val.yaml), [jobs/ceu-repro-tier-a.yaml](jobs/ceu-repro-tier-a.yaml), and [docs/env.md](docs/env.md) for job submission details, and [scripts/eval/sync_tier_a_repro.py](scripts/eval/sync_tier_a_repro.py) (alongside [scripts/eval/sync_repro_docs.py](scripts/eval/sync_repro_docs.py)) to evaluate §6.2 pass rules and sync `outputs/repro_tier_a/*/REPRO_SUMMARY.json` back into `methods/*.yaml`, [docs/adaptation_report.md](docs/adaptation_report.md), and [docs/repro/](docs/repro/).

### Validation Coverage (47 Methods)
- **SD1.4 Paper Reproduction (`45 / 45` evaluated on cluster A100):** `26 / 45` **`repro-pass`** (`5` Wave 1–2 + `21` Tier A) and `19 / 45` **`repro-fail`** under §6.2 rules (`NudeNet` I2P-sexual-200 / RaB-79 / UDA-142 / P4D-151, `Van Gogh` UDA-50, `Imagenette-500`, and `COCO-1k` CLIP / `clean-fid`), with full metrics documented per method in [docs/repro/](docs/repro/) and [docs/adaptation_report.md](docs/adaptation_report.md) §5.
- **Real-Weight Reference Equivalence (`11 / 11` audited):** `uce`, `rece`, `speed`, `trce_stage1`, `esd`, `salun`, `advunlearn`, `spm`, `eap`, `mace`, `cpe` verified against upstream or `reference` reference checkpoints.
- **FLUX-Only Offline (`2 / 2`):** `eraseanything` and `mosaic` verified via offline `tiny_flux` CPU parity tests (`selftest-pass`) without downloading gated `FLUX.1-dev` weights.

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
