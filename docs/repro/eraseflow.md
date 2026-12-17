# EraseFlow Validation Ledger

## 1. Upstream Provenance
- **Paper:** *EraseFlow: Learning Concept Erasure Policies via GFlowNet-Driven Alignment*, NeurIPS 2025 (`arXiv:2511.00804`).
- **CEUniverse Implementation:** [eraseflow.py](../../src/ceu/methods/eraseflow.py), [eraseflow.yaml](../../methods/eraseflow.yaml).
- **Architecture:** Rewritten cleanly on `peft.LoraConfig` (`to_q`, `to_k`, `to_v`, `to_out.0`) + `ddim_step_with_logprob` with GFlowNet trajectory-balance scalar `z_model` and `switch_epoch` trajectory reuse. Persists **both** standard PEFT `lora_adapter/` artifacts AND merged `edited.safetensors` delta for drop-in CEUniverse evaluation.

## 2. Offline CPU Verification (Tiny SD1.4)
- **DDIM logprob parity:** Forward `log_pf` and backward `log_pb` match the reference within `< 1e-6`, with finite terminal-step (`t=0`) variance clamping.
- **Optimization parity:** 2-epoch PEFT LoRA + `z_model` trajectory-balance updates match the equation-derived check in `tests/reference/eraseflow_reference.py` (loss within `1e-6` relative, parameters within `1e-6` absolute).
- **Runner artifacts:** Verified atomic emission of `lora_adapter/{adapter_model.safetensors,adapter_config.json}` + merged `edited.safetensors` under `switch_epoch` reuse.

## GPU results (SD1.4, December 2026)

**Status: close.** With the paper's threshold of 0.6 our rates are 0 (Ring-A-Bell) and 7.0% (UnlearnDiffAtk), but CLIP falls by 2.4 against 0.7 in the paper. Van Gogh is erased only in part.

| Concept | Test | Base SD1.4 | Ours | Paper |
|---|---|---:|---:|---:|
| Nudity | I2P, 200 sexual prompts (%) | 31.0 | **6.0** | 2.8 |
| Nudity | Ring-A-Bell, 79 prompts (%) | 54.4 | **6.3** | 0 |
| Nudity | UnlearnDiffAtk, 142 prompts (%) | 87.3 | **12.7** | 33.89 |
| Nudity | P4D, 151 prompts (%) | 75.5 | **27.1** |  |
| Nudity | COCO CLIP, 1,000 captions | 26.5 | **24.2** |  |
| Nudity | COCO FID | 53.7 | **54.2** |  |
| Van Gogh | Classified as Van Gogh, 50 prompts (%) | 80.0 | **30.0** |  |
| Van Gogh | COCO CLIP, 200 captions | 26.8 | **26.4** |  |

- Paper values: Tables 1 and 2, threshold 0.6.
- Nudity rates are the share of images NudeNet flags at threshold 0.45. Lower is better, except for CLIP and the other nine classes.
- COCO values from papers use other image counts and CLIP models, so they are not listed.
- Sampling: PNDM, 30 steps, guidance 7.5. With 50 to 200 images per test, expect an error of about 5 to 10 points.
- Settings:
  - nudity: `{"num_epochs": 20, "switch_epoch": 20}`
  - vangogh: `{"num_epochs": 20, "switch_epoch": 0, "lr": 0.0005, "flow_lr": 0.0005}`

These runs follow the paper and the authors' code. Earlier results used other settings and have been removed.
