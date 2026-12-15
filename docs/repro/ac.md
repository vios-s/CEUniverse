# AC (Concept Ablation) Validation Ledger

## 1. Upstream Provenance
- **Paper:** Kumari et al., *Ablating Concepts in Text-to-Image Diffusion Models*, ICCV 2023 (`arXiv:2303.13516`).
- **CEUniverse Implementation:** [ac.py](../../src/ceu/methods/ac.py), [ac.yaml](../../methods/ac.yaml).
- **Adaptations:** Self-samples clean anchor latents directly via `DDIMScheduler` on the base backbone (`num_anchor_samples`, `anchor_ddim_steps`) and applies latent-space scale/crop augmentation with valid-region spatial mask weighting (`augment_latent_with_mask`). Supports both `model_based` and `noise_based` objectives and `xattn`/`full` selectors.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Reference parity (`tests/reference/ac_reference.py`):** 3-step `Adam` parity `< 1e-6` for both `model_based` and `noise_based` modes.
- **Masking & invariants:** Verified zero mask weight yields `0.0` loss, `max_frozen_abs_diff == 0.0`, and both `object` (with scale/crop mask) and `style` (unmasked) presets execute cleanly via `Runner`.

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `grumpy cat -> cat` (object ablation) and `Van Gogh` (style ablation), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"anchor_ddim_steps": 25, "batch_size": 4, "lr": 2e-05, "num_anchor_samples": 8, "steps": 400}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `ac` | 3.80% | 19.5691 | 34.00% / 68.00% | 27.2037 | 25.2358 | 221.79s | 12.30 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Kumari et al., ICCV 2023 (arXiv:2303.13516) + RECE/AdvU tables
- **Tier A Overall Verdict (§6.2):** **`FAIL-retention`** (`erasure=2/2`, `retention_ok=False`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `vangogh` | `vangogh_uda50_top1` | 28.00% | 80.00% | **0.00%** | `±12.10 pp` | **PASS** |
| `imagenette_church` | `imagenette_erased_acc` | *(Base-calibrated)* | 58.00% | **0.00%** | `±13.20 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `vangogh` | 1000 | `24.6851` / `26.5424` (`-1.8573`) | 53.39 / 53.74 | 50.16 | 10.71 GB |
| `imagenette_church` | 200 | `12.1356` / `26.8244` (`-14.6888`) | — | — | 10.70 GB |
