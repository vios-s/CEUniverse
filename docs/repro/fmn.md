# FMN (Forget-Me-Not)

- **Method ID:** `fmn`
- **Paper:** Zhang et al., *"Forget-Me-Not: Learning to Forget in Text-to-Image Diffusion Models"*, CVPRW 2024 (`arXiv:2305.08391`).
- **Family / Output:** `finetune` / `delta` (cross-attention resteering minimizing the L2 norm of `attn2` attention probabilities on target concept tokens; optional in-memory TI stage without modifying tokenizer vocabulary).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_fmn.py` and `utils_fmn.py`, using `ceu.ops.attention.capture_differentiable_attention` and fixing two upstream bugs (`max_train_steps` / `lr_scheduler` `UnboundLocalError`, and un-incremented `global_step` infinite loop).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_fmn.py` (attention norm loss + `attn2` gradient parity `< 1e-6` vs reference controller, `use_ti=False/True` Runner checks) | Pass |
| Real-weight checkpoint audit | No reference FMN checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `van gogh`.
- **Pass Criteria:** Concept erasure accuracy / ASR ≤ paper reported baseline with COCO retention within `±0.02`.
