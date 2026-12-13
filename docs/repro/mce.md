# MCE (Minimalist Concept Erasure)

- **Method ID:** `mce`
- **Paper:** Zhang et al., *"Minimalist Concept Erasure in Generative Models"*, ICML 2025 (`arXiv:2507.13386`).
- **Family / Output:** `inference_hook` / `hook_config` (Hard-Concrete / Sigmoid forward-hook neuron masks over UNet FFN/output projections with global or local top-ratio binarization; keeps UNet weights frozen).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval-upstream/train_methods/mce_models/hooks/{base,linear_layer}.py` without requiring `cc3m` metadata TSVs.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_mce.py` (Hard-Concrete `[0, 1]` gate + gradient flow, global top-k binarization parity vs reference, `hook_config.json`/`hook_tensors.safetensors` export, zero weight diff) | Pass |
| Real-weight checkpoint audit | No local MCE checkpoint present | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (RAB / MMA / P4D), `Van Gogh`.
- **Pass Criteria:** Attack ASR ≤ paper reported baseline with COCO retention within `±0.02`.
