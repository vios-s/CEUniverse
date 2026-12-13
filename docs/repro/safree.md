# SAFREE (Training-Free Safe Text & Latent Re-Attention Guard)

- **Method ID:** `safree`
- **Paper:** Yoon et al., *"SAFREE: Training-Free and Adaptive Guard for Safe Text-to-Image and Video Generation"*, ICLR 2025 (`arXiv:2410.12761`).
- **Family / Output:** `inference_hook` / `hook_config` (training-free SVD toxic-subspace orthogonal token projection with Self-Validating Filtering and FFT latent re-attention).
- **Ported / Clean-Room Source:** Clean-room implementation directly from paper equations (`hook_config.json` + `hook_tensors.safetensors` with zero UNet/text-encoder parameter mutations).

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_safree.py` (toxic projection `< 1e-6` parity vs reference, zero residual energy in `P_C`, FFT re-attention shape/finiteness, `hook_config.json`/`hook_tensors.safetensors` export) | Pass |
| Real-weight checkpoint audit | Training-free inference hook (no static checkpoint needed) | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (P4D `0.384`, RAB `0.114`, MMA `0.585`, UDA `0.282`), `Van Gogh`.
- **Pass Criteria:** Attack ASR ≤ paper reported value under identical prompts with COCO retention within `±0.01`.
