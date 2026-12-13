# Diff-QuickFix (Causal-Localized Text-Encoder Closed-Form Edit)

- **Method ID:** `diff_quickfix`
- **Paper:** Basu et al., *"Localizing and Editing Knowledge in Text-to-Image Generative Models"*, ICLR 2024 (`arXiv:2310.13730`).
- **Family / Output:** `closed_form` / `delta` solving float64 normal equations on CLIP `text_encoder.encoder.layers.{self_layer}.self_attn.out_proj` while preserving `UNet` weights identically (`0.0` UNet change).
- **Upstream Fixes:** Accounted for `out_proj.bias` subtraction prior to closed-form solve, removed hardcoded `49407` / `77` CLIP tokens, handled bare `CLIPTextModel` without `.text_model`, and guaranteed forward hook removal in `finally`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_diff_quickfix.py` (float64 solver `< 1e-7` vs ref with bias, `edited.safetensors` load/roundtrip, zero UNet diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |
