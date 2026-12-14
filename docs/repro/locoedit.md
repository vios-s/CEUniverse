# LocoEdit / LocoGen (Localized Closed-Form Editing)

- **Method ID:** `locoedit`
- **Paper:** Basu et al., *"On Mechanistic Knowledge Localization in Text-to-Image Generative Models"*, ICML 2024 (`arXiv:2405.01008`).
- **Family / Output:** `closed_form` / `delta` (ridge closed-form mapping of last-subject-token prompt augmentations to neutral anchor token embeddings over a contiguous localized subset of `attn2.{to_k, to_v}` layers).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_locogen.py` using `torch.linalg.solve` in `float64` and dynamic window clamping for smaller models.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_locoedit.py` (ridge solve `< 1e-9` parity vs reference matrix inverse formula, localized-window `max_frozen_abs_diff = 0.0`) | Pass |
| Real-weight checkpoint audit | No local LocoEdit checkpoint present | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh` (style object localization).
- **Pass Criteria:** Target concept suppression comparable to paper with COCO retention within `±0.015`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"reg_key": 1.0, "seq": 4, "start_loc": 7}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `locoedit` | 50.63% | 26.8763 | 88.00% / 98.00% | 29.2702 | 26.6851 | 24.83s | 5.65 GB |
