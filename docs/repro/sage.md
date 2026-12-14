# SAGE Validation Ledger

## 1. Upstream Provenance & CompVis -> Diffusers Port
- **Paper:** *SAGE: Exploring the Boundaries of Unsafe Concept Domain with Semantic-Augment Erasing* (`arXiv:2506.09363`, MIT).
- **CEUniverse Implementation:** [sage.py](src/ceu/methods/sage.py), [sage.yaml](methods/sage.yaml).
- **Re-architecture:** Ported cleanly from CompVis `ldm` + custom `CustomTextEncoder` wrappers in `third_party/SAGE` directly onto `SDUNetBackbone` (`token_embeddings` / `encode_from_embeddings`), preserving EOS token pooling, semantic-augment boundary attack (`-H_2 + H_1 / H_2`), pairwise retain cosine-graph consistency, and top-k hard-retain denoiser distillation.

## 2. Offline CPU Verification (Tiny SD1.4)
- **Step & optimizer parity (`tests/test_sage.py`):** Combined erase + retain graph + hard-retain loss and 2-step `Adam` weights match `tests/reference/sage_reference.py` within `< 1e-6`.
- **Layer subsets & invariants:** Verified `full` and `layer0` presets, semantic self-augment (`warmup_iter=1`), `max_frozen_abs_diff == 0.0` (UNet + CLIP token/position embeddings + unedited layers), and `Runner` `load_delta` roundtrip.

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` (I2P / Ring-A-Bell / MMA / P4D / UnlearnDiffAtk) and `Van Gogh` (style acc), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"attack_steps": 3, "iterations": 100, "lr": 1e-05}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `sage` | 44.30% | 26.0423 | 0.00% / 8.00% | 20.7743 | 25.8788 | 414.47s | 13.21 GB |
