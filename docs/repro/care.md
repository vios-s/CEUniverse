# CARE (Compositional Anchor & Co-Occurring Retain Erasure)

- **Method ID:** `care`
- **Paper:** CARE / ReCARE, ICLR 2026 (`arXiv:2606.24192`, `github.com/damilab/CARE`, MIT).
- **Family / Output:** `finetune` / `delta` (two-stage in-memory iterative adversarial inversion + float64 parallel/orthogonal compositional guidance + co-occurring retain consistency).
- **Upstream Fixes:** Fixed `train_care.py:180` (`unet.deveice` attribute typo) and replaced tokenizer disk vocabulary mutation with in-memory `token_embeddings` optimization.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_care.py` (compositional float64 guidance `< 1e-5` vs reference, two-stage Runner `delta` export, zero frozen diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh`.
- **Reported Numbers:** Nudity UDA `0.00`, RAB `0.00`, CCE `11.14`.
- **Pass Criteria:** Erasure ASR ≤ paper + margin; COCO CLIP within `±0.01`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 25, "iterations": 120, "iti_rounds": 1, "lr": 1e-05, "ti_steps": 5}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `care` | 53.16% | 26.3095 | 38.00% / 66.00% | 28.7200 | 26.3261 | 182.78s | 12.07 GB |
