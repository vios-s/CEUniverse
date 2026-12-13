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
