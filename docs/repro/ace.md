# ACE (Anti-Editing Concept Erasure)

- **Method ID:** `ace`
- **Paper:** Anti-Editing Concept Erasure, CVPR 2025 (`arXiv:2501.01633`, `github.com/120L020904/ACE`).
- **Family / Output:** `gated_adapter` (`lora` + merged `delta`) via `peft.LoraConfig` on `Transformer2DModel` Linear/Conv2d modules optimizing dual null/conditional anti-editing surrogate guidance + prior preservation loss.
- **Compatibility Improvements:** Replaced custom `ACELayer` forward monkey-patching with standard `peft.LoraConfig` and computed surrogate CLIP similarity scales in-memory directly from `backbone.encode` EOS vectors instead of external JSON lookup paths.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_ace.py` (dual surrogate loss & grad parity `< 1e-6`, `lora_adapter/` + `edited.safetensors` export, zero frozen weight diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh`.
- **Reported Numbers:** Nudity UDA `27.65%`, P4D `28.37%`, RAB `2.82%`.
- **Pass Criteria:** Erasure ASR ≤ paper + margin; COCO CLIP within `±0.01`.
