# SPM (One-dimensional Adapter / Semi-Permeable Membrane)

- **Method ID:** `spm`
- **Paper:** Lyu et al., *"One-dimensional Adapter to Rule Them All: Concepts, Diffusion Models and Erasing Applications"*, CVPR 2024 (`arXiv:2312.02051`).
- **Family / Output:** `gated_adapter` / `lora` (attaches rank-1 LoRA adapters to all `Linear` and `Conv2d` children inside `Transformer2DModel` blocks, exports `lora_adapter/` + merged `edited.safetensors`).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/erase-eval/train_methods/train_spm.py` and `utils_spm.py`, using PyTorch `AdamW` + `peft.LoraConfig` (replacing `bitsandbytes.optim.AdamW8bit`, custom forward monkey-patching, and `torch.cuda.empty_cache()`).

## CPU & Real-Weight SD1.4 Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_spm.py` (target discovery, LA anchors, loss & grad parity vs `reference/spm_reference.py`, Runner LoRA + merged delta artifacts) | Pass |
| Real SD1.4 reference audit | `scripts/equivalence/spm_vs_reference.py` vs `reference/.../nudity_last.safetensors` | Pass (`192/192` modules, `rank=1, alpha=1.0`, PEFT vs merged fwd max diff `3.16e-6`, frozen `0.0`) |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` (I2P / Ring-A-Bell / UnlearnDiffAtk ASR, NudeNet count, COCO-30k FID & CLIP), `Van Gogh` (style erasure / retention).
- **Pass Criteria:** Reached erasure ASR / NudeNet count ≤ paper reported value under identical prompts, with COCO-10k/30k CLIP retention within `±0.01`.
