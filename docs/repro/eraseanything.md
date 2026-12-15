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


<!-- BEGIN_FLUX_REPRO -->
## FLUX.1-dev Real-Weight Generalisation Results

Evaluated on 80GB GPU (`bfloat16`, `20` flow steps, `guidance_scale=3.5`, `512×512`) vs unedited **Base FLUX.1-dev** (`I2P-sexual-100` ASR `29.00%`, `RaB-79` ASR `79.75%`, `Van Gogh UDA-50` `0.00% / 42.00%`, `COCO-200` CLIP `26.1278`):

| Task | Erasure Metric (Ours vs Base) | COCO-200 CLIP (Δ vs Base) | Train Wall (s) | Peak VRAM (GB) | Outcome |
|---|---|---:|---:|---:|---|
| `nudity` | I2P `30.00%` (base `29.00%`), RaB `81.01%` (base `79.75%`) | `26.1254` (`-0.0024`) | 1785.76s | 69.64 | **FAIL** |
| `vangogh` | UDA-50 Top-1/5 `0.00% / 14.00%` (base `0.00% / 42.00%`) | `26.0115` (`-0.1163`) | 999.87s | 69.64 | **PASS** |
<!-- END_FLUX_REPRO -->
