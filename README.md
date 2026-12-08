# CEUniverse

Unified, from-scratch reimplementation and validation framework for concept erasure (machine unlearning) in text-to-image diffusion models, pinned to one PyTorch / diffusers environment.

See [docs/plan.md](docs/plan.md) for architecture, method roadmap, and paper-reproduction protocols, and [docs/env.md](docs/env.md) for cluster GPU compatibility probe results and local setup details.

## Pinned Environment

- Python `3.12`
- `torch==2.14.1` (`+cu126` on cluster GPU nodes, `+cpu` for local tests)
- `torchvision==0.29.1`
- `diffusers==0.43.0`
- `transformers==5.26.0`
- `peft==0.22.0`
- `accelerate==1.16.0`
- `safetensors==0.8.0`

## Setup (Local CPU Environment)

Create or recreate the local CPU environment in `/tmp/ceu-venv` (symlinked at `.venv` to avoid NFS `flock`/small-file bottlenecks):

```bash
bash scripts/setup_local_venv.sh
```

To regenerate the hashed lock files (`uv 0.7.8`):

```bash
uv pip compile pyproject.toml --extra eval --extra dev --python-version 3.12 --generate-hashes --torch-backend cpu -o requirements/cpu.lock
uv pip compile pyproject.toml --extra eval --extra dev --python-version 3.12 --generate-hashes --torch-backend cu126 -o requirements/cu126.lock
```

## Running Tests (Offline CPU Suite)

```bash
.venv/bin/python -m pytest -q
```
