# EraseAnything (Enabling Concept Erasure in Rectified Flow Transformers)

- **Method ID:** `eraseanything`
- **Paper:** Gao et al., *"EraseAnything: Enabling Concept Erasure in Rectified Flow Transformers"*, ICML 2025 (`arXiv:2412.20413`, `github.com/tomguluson92/EraseAnything`, BSD-3-Clause).
- **Family / Output:** `gated_adapter` (`lora` + merged `delta`) targeting FLUX MMDiT dual-stream query/key projections (`to_q`, `to_k`, `add_q_proj`, `add_k_proj`) via `peft.LoraConfig`, combining rectified-flow negative-guidance velocity alignment, differentiable image-to-text attention suppression (`capture_flux_cross_attention`), preserve teacher anchoring, and bi-level concept-embedding perturbation.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_eraseanything.py` (dual-stream FLUX attention capture output parity `< 1e-5` & non-zero `q`/`k` LoRA grads, loss parity `< 1e-6` vs reference, bi-level + preserve Runner export `lora_adapter/` + `edited.safetensors` with zero frozen diff) | Pass |
| Real-weight checkpoint audit | Gated `FLUX.1-dev` weights untouched on CPU without user approval | Deferred to FLUX GPU wave |

## Paper-Reported Baseline (FLUX.1-dev, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh` (after user approves gated `FLUX.1-dev` weights & GPU run).
- **Pass Criteria:** Concept erasure ASR / accuracy ≤ paper reported value with COCO / CLIP-T retention within `±0.01`.
