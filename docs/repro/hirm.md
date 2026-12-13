# HiRM (Hidden Representation Misdirection)

- **Method ID:** `hirm`
- **Paper / Source:** Unlearning via CLIP representation misdirection (`third_party/HiRM/train.py`, MIT-compatible implementation referencing HuggingFace Textual Inversion & WMDP RMU).
- **Family / Output:** `text_encoder` / `text_encoder` (steers final encoder layer `self_attn.out_proj` activations toward a positive random unit vector scaled by `steering_coeff`, tuning early transformer blocks while keeping UNet frozen).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/HiRM/train.py` & `utils.py`, replacing hardcoded `layers[11]` with dynamic `layers[target_layer]` (`-1`), safe module prefix matching, and guaranteed hook removal.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_hirm.py` (parameter selection, hook activation steering loss & grad parity `< 1e-6`, frozen UNet guard, loss reduction over epochs) | Pass |
| Real-weight checkpoint audit | No reference HiRM checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh`.
- **Pass Criteria:** Concept erasure accuracy / ASR ≤ paper reported value with COCO retention within `±0.02`.
