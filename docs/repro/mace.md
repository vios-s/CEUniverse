# MACE (Mass Concept Erasure) Validation Ledger

## 1. Upstream Provenance & Licence Isolation
- **Paper:** Lu et al., *MACE: Mass Concept Erasure in Diffusion Models*, CVPR 2024 (`arXiv:2403.06135`).
- **Licence Constraint:** Upstream `Shilin-LU/MACE` is under **S-Lab License 1.0 (NTU Non-Commercial Research Only)**, isolated strictly inside [mace.py](src/ceu/methods_nc/mace.py) and [mace.yaml](methods/mace.yaml).
- **Re-architecture:** Replaced removed `diffusers` `LoRAAttnProcessor` / `AttnProcsLayers` with `LowRankLinearWrapper` + `capture_differentiable_attention` (`src/ceu/ops/{lora,attention}.py`), retaining full compatibility with upstream `cache_{coco,art,cele}.pt` keys (`{i}_for_mat1`, `{i}_for_mat2` over `[to_v * 16] + [to_k * 16]`).

## 2. Offline CPU & Real-SD1.4 Parity
- **Tiny SD1.4 tests (`tests/test_mace.py`):** Stage-1 float64 CFR matches `tests/reference/mace_reference.py` (`atol=1e-5`), multi-concept Stage-2 LoRA + Stage-3 CFR fusion executes cleanly with `max_frozen_abs_diff == 0.0`.
- **Real SD1.4 audit ([mace_vs_reference.py](scripts/equivalence/mace_vs_reference.py)):**
  - `reference` checkpoint audit (`nudity`, `church`, `van_gogh`, `airplane`): `32/32` `attn2.to_k/to_v` tensors edited, `654/654` non-KV UNet tensors untouched (`max_non_kv_abs_diff = 0.0`).
  - `cache_coco.pt` (`64` tensors) verified 100% shape-compatible with CEUniverse's `[to_v * 16] + [to_k * 16]` canonical layer ordering.
  - Real-SD1.4 Stage-1 parity (`cache_coco.pt`, `lamb=0.5`, `preserve_scale=1.0`): vs `float64` reference solve `max_rel_edit = 1.13e-7`, `min_cos = 1.0`; vs upstream `float32` `torch.inverse` `min_cos = 0.99947629`, `max_rel_edit = 0.03236` (condition-number rounding drift from float32 normal-equation inversion).

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` and `Van Gogh` (or 1 multi-concept run), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).
