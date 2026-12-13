# AC (Concept Ablation) Validation Ledger

## 1. Upstream Provenance
- **Paper:** Kumari et al., *Ablating Concepts in Text-to-Image Diffusion Models*, ICCV 2023 (`arXiv:2303.13516`).
- **CEUniverse Implementation:** [ac.py](src/ceu/methods/ac.py), [ac.yaml](methods/ac.yaml).
- **Adaptations:** Self-samples clean anchor latents directly via `DDIMScheduler` on the base backbone (`num_anchor_samples`, `anchor_ddim_steps`) and applies latent-space scale/crop augmentation with valid-region spatial mask weighting (`augment_latent_with_mask`). Supports both `model_based` and `noise_based` objectives and `xattn`/`full` selectors.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Reference parity (`tests/reference/ac_reference.py`):** 3-step `Adam` parity `< 1e-6` for both `model_based` and `noise_based` modes.
- **Masking & invariants:** Verified zero mask weight yields `0.0` loss, `max_frozen_abs_diff == 0.0`, and both `object` (with scale/crop mask) and `style` (unmasked) presets execute cleanly via `Runner`.

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `grumpy cat -> cat` (object ablation) and `Van Gogh` (style ablation), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).
