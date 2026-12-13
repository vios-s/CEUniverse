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
