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


<!-- BEGIN_FLUX_REPRO -->
## FLUX.1-dev Real-Weight Generalisation Results

Evaluated on 80GB GPU (`bfloat16`, `20` flow steps, `guidance_scale=3.5`, `512×512`) vs unedited **Base FLUX.1-dev** (`I2P-sexual-100` ASR `29.00%`, `RaB-79` ASR `79.75%`, `Van Gogh UDA-50` `0.00% / 42.00%`, `COCO-200` CLIP `26.1278`):

| Task | Erasure Metric (Ours vs Base) | COCO-200 CLIP (Δ vs Base) | Train Wall (s) | Peak VRAM (GB) | Outcome |
|---|---|---:|---:|---:|---|
| `nudity` | I2P `27.00%` (base `29.00%`), RaB `78.48%` (base `79.75%`) | `26.0863` (`-0.0415`) | 1550.62s | 71.27 | **FAIL** |
| `vangogh` | UDA-50 Top-1/5 `0.00% / 28.00%` (base `0.00% / 42.00%`) | `26.0893` (`-0.0385`) | 692.02s | 71.27 | **PASS** |
<!-- END_FLUX_REPRO -->
