# Mosaic (`mosaic`) — CEUniverse Reimplementation

- **Paper**: *Mosaic: Compositional Multi-Concept Erasure via Vector Field Blending* (`arXiv:2605.25574`)
- **Upstream reference**: `https://github.com/hyeonho-jo/Mosaic` (`@4050c72`, no LICENSE file)
- **Family & Output**: `lora` (+ merged `delta`, `flux_mmdit`)

## Method Summary
- Attaches PEFT LoRA adapters onto FLUX MMDiT cross-conditioning projections (`add_k_proj`, `add_q_proj`) and alternates bi-level steps:
  1. **Upper step**: rectified-flow negative-guidance velocity alignment + dual-stream image-to-text attention deactivation via `capture_flux_cross_attention`.
  2. **Lower step**: prior flow-matching MSE + Multi-Instance InfoNCE steering (`calculate_steer_loss`) separating target synonyms from irrelevant concepts.

## Validation
- **CPU parity (`tests/test_mosaic.py`)**: Exact Multi-Instance InfoNCE parity (`atol <= 1e-6`), finite gradients, and offline `tiny_flux` `Runner` execution exporting `lora_adapter/` + merged `edited.safetensors` verified (`FLUX.1-dev` weights untouched on CPU without user approval).
