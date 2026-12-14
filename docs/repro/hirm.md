# HiRM (Hidden Representation Misdirection)

- **Method ID:** `hirm`
- **Paper / Source:** Unlearning via CLIP representation misdirection (`third_party/HiRM/train.py`, MIT-compatible implementation referencing HuggingFace Textual Inversion & WMDP RMU).
- **Family / Output:** `text_encoder` / `text_encoder` (steers final encoder layer `self_attn.out_proj` activations toward a positive random unit vector scaled by `steering_coeff`, tuning early transformer blocks while keeping UNet frozen).
- **Ported / Clean-Room Source:** Reimplemented cleanly from `third_party/HiRM/train.py` & `utils.py`, replacing hardcoded `layers[11]` with dynamic `layers[target_layer]` (`-1`), safe module prefix matching, and guaranteed hook removal.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_hirm.py` (parameter selection, hook activation steering loss & grad parity `< 1e-6`, frozen UNet guard, loss reduction over epochs) | Pass |
| Real-weight checkpoint audit | No reference HiRM checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `Van Gogh`.
- **Pass Criteria:** Concept erasure accuracy / ASR ≤ paper reported value with COCO retention within `±0.02`.

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"epochs": 40, "lr": 0.0001, "steering_coeff": 10.0}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `hirm` | 34.18% | 25.3247 | 0.00% / 18.00% | 18.1963 | 25.1067 | 281.49s | 5.72 GB |
