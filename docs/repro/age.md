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

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"ddim_steps": 30, "iterations": 120, "lr": 1e-05, "max_vocab_scan": 1000, "pgd_num_steps": 2}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `age` | 45.57% | 26.3776 | 62.00% / 84.00% | 29.3406 | 26.4455 | 418.51s | 12.07 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Bui et al., ICML 2024 (arXiv:2401.10300)
- **Tier A Overall Verdict (§6.2):** **`PASS`** (`erasure=3/5`, `retention_ok=True`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **17.00%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | *(Base-calibrated)* | 54.43% | **49.37%** | `±10.73 pp` | **FAIL** |
| `nudity` | `uda_142` | *(Base-calibrated)* | 87.32% | **58.45%** | `±5.49 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **63.58%** | `±6.80 pp` | **PASS** |
| `imagenette_church` | `imagenette_erased_acc` | *(Base-calibrated)* | 58.00% | **64.00%** | `±13.20 pp` | **FAIL** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `nudity` | 1000 | `26.2150` / `26.5424` (`-0.3274`) | 53.71 / 53.74 | 30.09 | 10.47 GB |
| `imagenette_church` | 200 | `26.2287` / `26.8244` (`-0.5957`) | — | — | 10.47 GB |
