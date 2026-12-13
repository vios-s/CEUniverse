# SafetyDPO (`safetydpo`) — CEUniverse Reimplementation

- **Paper**: *SafetyDPO: Scalable Safety Alignment for Text-to-Image Generation via Direct Preference Optimization* (`arXiv:2412.10438`)
- **Upstream reference**: `https://github.com/AIDC-AI/SafetyDPO` (`@5f71f8d`, MIT License)
- **Family & Output**: `finetune` / `lora` (+ merged `delta`, `sd_unet`)

## Method Summary
- Synthesizes paired preferred ($y_w$, anchor/safe) and dispreferred ($y_l$, erased concept) latent trajectories from the base UNet and attaches `peft.LoraConfig` (`to_k`, `to_q`, `to_v`, `to_out.0`).
- Optimizes $-\log \sigma\!\left(-\frac{\beta}{2}[(\mathcal{L}_\theta(y_w)-\mathcal{L}_\theta(y_l)) - (\mathcal{L}_{\text{ref}}(y_w)-\mathcal{L}_{\text{ref}}(y_l))]\right)$ using `disable_adapter()` for zero-copy reference predictions.

## Validation
- **CPU parity (`tests/test_safetydpo.py`)**: Exact DPO loss & implicit accuracy parity (`atol <= 1e-6`), finite gradients, `lora_adapter/` + merged `edited.safetensors` export, and strict `load_delta` round-trip verified on `tiny_sd`.
