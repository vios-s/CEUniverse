# ConceptPrune (`concept_prune`) — CEUniverse Reimplementation

- **Paper**: *ConceptPrune: Concept Editing in Diffusion Models via Skilled Neuron Pruning* (`arXiv:2405.19237`)
- **Upstream reference**: `https://github.com/roychavhan/ConceptPrune` (`@72927d9`, no LICENSE file)
- **Family & Output**: `closed_form` / `delta` (`sd_unet` `*.ff.net.2.weight`)

## Method Summary
- Computes post-`GEGLU` normalized activation column norms for erased target prompts and retained base prompts across spaced DDIM timesteps.
- Scores neuron weights via Wanda contrast $S_{\text{target}} - S_{\text{base}} = |W| (A_{\text{target}} - A_{\text{base}})$, thresholding top `skill_ratio` skilled entries present in $\ge \text{select\_steps}$ timesteps and zeroing them in `ff.net.2.weight`.

## Validation
- **CPU parity (`tests/test_concept_prune.py`)**: Exact boolean mask parity against `reference_wanda_prune_mask`, verified UNet zero count increase and strict `load_delta` round-trip on `tiny_sd`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"num_timesteps": 10, "seed_samples": 2, "select_steps": 5, "skill_ratio": 0.01}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `concept_prune` | 41.77% | 26.7133 | 66.00% / 84.00% | 28.8651 | 26.8438 | 11.82s | 6.05 GB |
