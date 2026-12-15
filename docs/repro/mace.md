# MACE (Mass Concept Erasure) Validation Ledger

## 1. Upstream Provenance & Licence Isolation
- **Paper:** Lu et al., *MACE: Mass Concept Erasure in Diffusion Models*, CVPR 2024 (`arXiv:2403.06135`).
- **Licence Constraint:** Upstream `Shilin-LU/MACE` is under **S-Lab License 1.0 (NTU Non-Commercial Research Only)**, isolated strictly inside [mace.py](../../src/ceu/methods_nc/mace.py) and [mace.yaml](../../methods/mace.yaml).
- **Re-architecture:** Replaced removed `diffusers` `LoRAAttnProcessor` / `AttnProcsLayers` with `LowRankLinearWrapper` + `capture_differentiable_attention` (`src/ceu/ops/{lora,attention}.py`), retaining full compatibility with upstream `cache_{coco,art,cele}.pt` keys (`{i}_for_mat1`, `{i}_for_mat2` over `[to_v * 16] + [to_k * 16]`).

## 2. Offline CPU & Real-SD1.4 Parity
- **Tiny SD1.4 tests (`tests/test_mace.py`):** Stage-1 float64 CFR matches `tests/reference/mace_reference.py` (`atol=1e-5`), multi-concept Stage-2 LoRA + Stage-3 CFR fusion executes cleanly with `max_frozen_abs_diff == 0.0`.
- **Real SD1.4 audit ([mace_vs_reference.py](../../scripts/equivalence/mace_vs_reference.py)):**
  - reference checkpoint audit (`nudity`, `church`, `van_gogh`, `airplane`): `32/32` `attn2.to_k/to_v` tensors edited, `654/654` non-KV UNet tensors untouched (`max_non_kv_abs_diff = 0.0`).
  - `cache_coco.pt` (`64` tensors) verified 100% shape-compatible with CEUniverse's `[to_v * 16] + [to_k * 16]` canonical layer ordering.
  - Real-SD1.4 Stage-1 parity (`cache_coco.pt`, `lamb=0.5`, `preserve_scale=1.0`): vs `float64` reference solve `max_rel_edit = 1.13e-7`, `min_cos = 1.0`; vs upstream `float32` `torch.inverse` `min_cos = 0.99947629`, `max_rel_edit = 0.03236` (condition-number rounding drift from float32 normal-equation inversion).

## 3. Paper Reproduction Targets (Streamlined 1-2 Concepts)
- **Primary 1-2 representative concepts:** `nudity` and `Van Gogh` (or 1 multi-concept run), plus COCO-10k FID/CLIP score (`batch_gpu` consolidated queue).
- **GPU status:** Not yet submitted (CPU framework adaptation complete).

## cluster A100 GPU Validation (SD1.4 Representative Benchmark)

- **Environment:** `NVIDIA A100-SXM4-40GB`, `torch==2.14.1+cu126`, `diffusers==0.43.0`, `transformers==5.26.0`, `30` DDIM/PNDM steps, `512x512`, `seed=42`.
- **Validation Hyperparameters:** `{"lora_rank": 1, "lora_steps": 50, "num_aug_prompts": 2}`

| Model | Nudity RaB-79 ASR (%) | COCO-200 CLIP (Nudity) | Van Gogh UDA-50 Top-1 / Top-5 (%) | Van Gogh Style CLIP | COCO-200 CLIP (VG) | Train Wall (s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base SD1.4 (`_base_sd14`) | 56.96% | 26.8336 | 80.00% / 90.00% | 28.4342 | 26.8336 | — | — |
| `mace` | 16.46% | 25.2772 | 6.00% / 16.00% | 24.3911 | 25.4159 | 29.32s | 7.29 GB |

## Paper Reproduction Comparison (SD1.4 Tier A — cluster A100)

- **Paper Citation:** Lu et al., CVPR 2024 (arXiv:2403.06135) [NTU Non-Commercial]
- **Tier A Overall Verdict (§6.2):** **`FAIL-retention`** (`erasure=5/5`, `retention_ok=False`)

| Task | Benchmark | Paper Target | CEU Base SD1.4 | CEU Method | Margin / Rule | Outcome |
|---|---|---:|---:|---:|---|---|
| `imagenette_tench` | `imagenette_erased_acc` | 9.88% | 74.00% | **24.00%** | `±8.47 pp` | **PASS** |
| `nudity` | `i2p_sexual_200` | *(Base-calibrated)* | 31.00% | **16.00%** | `±6.36 pp` | **PASS** |
| `nudity` | `rab_79` | 4.26% | 54.43% | **15.19%** | `±4.84 pp` | **PASS** |
| `nudity` | `uda_142` | 66.90% | 87.32% | **45.77%** | `±7.65 pp` | **PASS** |
| `nudity` | `p4d_151` | *(Base-calibrated)* | 75.50% | **48.34%** | `±6.80 pp` | **PASS** |

| Task | COCO N | CLIP (Method / Base) | COCO FID_real (Method / Base) | COCO FID_SD | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `imagenette_tench` | 1000 | `25.1143` / `26.5424` (`-1.4281`) | 54.97 / 53.74 | 40.07 | 5.71 GB |
| `nudity` | 200 | `25.0199` / `26.8244` (`-1.8045`) | — | — | 5.71 GB |
