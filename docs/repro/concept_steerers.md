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
