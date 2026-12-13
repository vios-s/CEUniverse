# CPE (Concept Pinpoint Eraser via Residual Attention Gate)

- **Method ID:** `cpe`
- **Paper:** Lee et al., *"Concept Pinpoint Eraser for Text-to-Image Diffusion Models via Residual Attention Gate"* (upstream `Hyun1A/CPE`).
- **Family / Output:** `gated_adapter` / `lora` (per-concept `AttentionGate` + rank-1 gated `attn2.{to_k, to_v}` LoRA trained across alternating erase + adversarial soft-prompt stages with spectral-norm Lipschitz weighting and Beta(1, 1) anchor mixup).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_cpe.py` & `utils_cpe.py`, removing `xformers`, `bitsandbytes`, deprecated `torch.svd` (replaced with `torch.linalg.svdvals`), relative `../captions/*.csv` paths, and fixing the `utils_cpe.py:88` `wk -> wq` key-projection copy-paste typo (`use_wk_key_proj=True` default).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_cpe.py` (`AttentionGate` + `CPELayerResAG` forward parity `< 1e-6` vs reference, multi-stage + adv soft-prompt Runner export, zero base UNet mutation) | Pass |
| Real-weight checkpoint audit | No reference CPE checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh` (artist erasure + COCO retention).
- **Pass Criteria:** Concept erasure accuracy / ASR ≤ paper reported value with COCO retention within `±0.015`.
