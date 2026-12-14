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

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 25, "iterations": 350, "lora_alpha": 4.0, "lora_rank": 4, "lr": 0.0002}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `ace` | 13.92% | 26.6722 | 0.00% / 14.00% | 19.1349 | 26.6155 | 721.80s | 15.81 GB |
