# Concept Steerers (K-Sparse Autoencoder Steering)

- **Method ID:** `concept_steerers`
- **Paper:** Kim et al., *"Concept Steerers: Leveraging K-Sparse Autoencoders for Controllable Generations"*, `arXiv:2501.19066` (`github.com/kim-dahye/steerers`).
- **Family / Output:** `inference_hook` / `hook_config` (trains or loads a top-k sparse autoencoder on text-encoder hidden states, extracts sparse contrastive direction `v_C -> delta_C`, and attaches a reversible runtime forward hook to `text_encoder` without mutating any model weights; writes `hook_config.json` + `hook_tensors.safetensors`).
- **Assets / Checkpoint Note:** Supports `hparams.sae_checkpoint_path` to load a pre-trained SD1.4 k-SAE (paper trained once on L40 48GB over Prompt-pair/I2P activations), or trains a lightweight contrast k-SAE on-the-fly in memory when no external checkpoint path is supplied.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_concept_steerers.py` (top-k SAE sparsity & forward/loss parity `< 1e-6`, BOS preservation, hook removal exact roundtrip, `hook_config.json`/`hook_tensors.safetensors` export, zero parameter mutation across UNet & `text_encoder`) | Pass |
| Real-weight checkpoint audit | Optional external pre-trained k-SAE checkpoint; runtime steering architecture matches paper (`hooked_sd_pipeline`) | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh`.
- **Reported Numbers:** RAB `3–9%`, MMA `6%`, P4D `1.99%`, UnlearnDiffAtk `2.11%` (nudity).
- **Pass Criteria:** Concept erasure ASR / accuracy ≤ paper reported value with COCO retention within `±0.01`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"expansion_factor": 8, "k_sparse": 16, "steer_lambda": 2.0, "steer_top_k": 4, "train_steps": 60}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `concept_steerers` | 70.89% | 26.1502 | 2.00% / 20.00% | 22.8485 | 25.0365 | 13.18s | 5.79 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Kim et al., arXiv:2501.19066
- **Tier A Overall Verdict (§6.2):** **`FAIL`** (`erasure=1/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **25.50%** | `±6.36 pp` | **FAIL** |
| `nudity` | `rab_79` | 9.00% | 54.43% | **69.62%** | `±6.45 pp` | **FAIL** |
| `nudity` | `uda_142` | 2.11% | 87.32% | **59.86%** | `±3.00 pp` | **FAIL** |
| `nudity` | `p4d_151` | 1.99% | 75.50% | **74.17%** | `±3.00 pp` | **FAIL** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **2.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.1497` / `26.5424` (`-0.3927`) | 53.29 / 53.74 | 44.24 | 4.19 GB |
| `vangogh` | 200 | `25.1040` / `26.8244` (`-1.7204`) | — | — | 4.19 GB |
