# TokenErase (Learned Eraser Token & MRSA Injection)

- **Method ID:** `tokenerase`
- **Paper:** TokenErase, CVPR 2026 Findings (`github.com/xszz666/TokenErase`).
- **Family / Output:** `inference_hook` / `hook_config` optimizing an in-memory slider-scaled eraser token embedding (`[0.0, 1.0, 2.0]`) alongside `einops` Multi-Reference Self-Attention (`MRSA`) injection and COCO invariance loss, attaching a reversible runtime `text_encoder` hook without mutating UNet or tokenizer vocabulary.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_tokenerase.py` (MRSA `einops` mix `< 1e-5` vs reference, slider loss parity `< 1e-6`, hook toggle roundtrip, zero weight diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |
