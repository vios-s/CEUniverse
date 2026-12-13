# AGE (Adaptive Guided Erasure)

- **Method ID:** `age`
- **Paper:** Bui et al., *"Hiding and Seeking Concepts: Concept Unlearning in Diffusion Models via Adaptive Guided Erasure"*, ICML 2024 (`arXiv:2401.10300`).
- **Family / Output:** `finetune` / `delta` (alternating UNet $x_0$-space unlearning with top-$k$ sparse Gumbel-Softmax surrogate concept anchoring `emb_0 = emb_c_t.detach()`).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_age.py`, sharing in-memory candidate clustering & 1D Lloyd k-means with `eap` and removing disk caches / external clustering packages.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_age.py` (top-$k$ sparse Gumbel-Softmax sparsity + normalization, primal/dual loss & surrogate gradient parity `< 1e-6`, frozen-parameter guard) | Pass |
| Real-weight checkpoint audit | No reference AGE checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `church` (Imagenette).
- **Pass Criteria:** Reached erasure ASR / accuracy ≤ paper reported baseline with Imagenette / COCO retention within `±0.015`.
