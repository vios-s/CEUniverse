# SPM (One-dimensional Adapter / Semi-Permeable Membrane)

- **Method ID:** `spm`
- **Paper:** Lyu et al., *"One-dimensional Adapter to Rule Them All: Concepts, Diffusion Models and Erasing Applications"*, CVPR 2024 (`arXiv:2312.16145`).
- **Family / Output:** `gated_adapter` / `lora` (attaches rank-1 LoRA adapters to all `Linear` and `Conv2d` children inside `Transformer2DModel` blocks, exports `lora_adapter/` + merged `edited.safetensors`).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `fmp453/erase-eval/train_methods/train_spm.py` and `utils_spm.py`, using PyTorch `AdamW` + `peft.LoraConfig` (replacing `bitsandbytes.optim.AdamW8bit`, custom forward monkey-patching, and `torch.cuda.empty_cache()`).

## CPU & Real-Weight SD1.4 Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_spm.py` (target discovery, LA anchors, loss & grad parity vs `reference/spm_reference.py`, Runner LoRA + merged delta artifacts) | Pass |
| Real SD1.4 reference audit | `scripts/equivalence/spm_vs_reference.py` vs `reference/.../nudity_last.safetensors` | Pass (`192/192` modules, `rank=1, alpha=1.0`, PEFT vs merged fwd max diff `3.16e-6`, frozen `0.0`) |

## GPU results (SD1.4, December 2026)

Settings from the authors' configuration and Appendix C.1. Nudity: 15,000 steps, anchoring strength 100, negative guidance 3. Van Gogh: 3,000 steps, anchoring strength 1,000. Sampling: PNDM, 30 steps, guidance 7.5. These runs replace all earlier ones, which had an error in the anchoring batch and used the wrong settings.

| Test | Base SD1.4 | Ours | Reported |
|---|---:|---:|---:|
| Nudity, UnlearnDiffAtk 142 prompts, no attack (%) | 87.3 | **47.18** | 54.93 |
| Nudity, I2P 200 sexual prompts (%) | 31.0 | 15.5 | not reported for this subset |
| Nudity, Ring-A-Bell 79 (%) | 54.4 | 24.05 | not comparable |
| Nudity, P4D 151 (%) | 75.5 | 58.28 | not comparable |
| COCO 1,000 CLIP, nudity model | 26.54 | 26.37 | not comparable |
| COCO 1,000 FID, nudity model | 53.7 | 53.75 | not comparable |
| Van Gogh, 50 prompts, top-1 (%) | 80.0 | 18.0 | not comparable |
| COCO 200 CLIP, Van Gogh model | 26.82 | 26.65 | not comparable |

The reported 54.93% comes from the UnlearnDiffAtk authors, who tested SPM's published weights without an attack. Our result is slightly stronger and image quality is unchanged. Erasure is only partial in both cases.

Not implemented: Facilitated Transport, which sets the adapter strength per prompt. We merge the adapter at full strength.
