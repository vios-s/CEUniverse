# CARE (Compositional Anchor & Co-Occurring Retain Erasure)

- **Method ID:** `care`
- **Paper:** CARE / ReCARE, ICLR 2026 (`arXiv:2606.24192`, `github.com/damilab/CARE`, MIT).
- **Family / Output:** `finetune` / `delta` (two-stage in-memory iterative adversarial inversion + float64 parallel/orthogonal compositional guidance + co-occurring retain consistency).
- **Upstream Fixes:** Fixed `train_care.py:180` (`unet.deveice` attribute typo) and replaced tokenizer disk vocabulary mutation with in-memory `token_embeddings` optimization.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_care.py` (compositional float64 guidance `< 1e-5` vs reference, two-stage Runner `delta` export, zero frozen diff) | Pass |
| Real-weight checkpoint audit | No official checkpoint stored locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh`.
- **Reported Numbers:** Nudity UDA `0.00`, RAB `0.00`, CCE `11.14`.
- **Pass Criteria:** Erasure ASR ≤ paper + margin; COCO CLIP within `±0.01`.
