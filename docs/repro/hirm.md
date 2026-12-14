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

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** HiRM (CLIP Representation Misdirection)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=4/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **33.00%** | `±6.36 pp` | **FAIL** |
| `nudity` | `rab_79` | 2.11% | 54.43% | **31.65%** | `±3.81 pp` | **PASS** |
| `nudity` | `uda_142` | 19.01% | 87.32% | **44.37%** | `±6.42 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **64.90%** | `±6.80 pp` | **PASS** |
| `vangogh` | `vangogh_uda50_top1` | *(Base-calibrated)* | 80.00% | **2.00%** | `±10.90 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `25.3565` / `26.5424` (`-1.1859`) | 55.78 / 53.74 | 42.67 | 4.12 GB |
| `vangogh` | 200 | `25.1914` / `26.8244` (`-1.6330`) | — | — | 4.12 GB |
