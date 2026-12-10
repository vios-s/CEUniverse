<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: SPEED (Scalable, Precise, and Efficient Concept Erasure)

- **Method ID:** `speed` (`methods/speed.yaml`)
- **Paper:** Li et al., *SPEED: Scalable, Precise, and Efficient Concept Erasure for Diffusion Models*, ICLR 2026 ([arXiv:2503.07392](https://arxiv.org/abs/2503.07392))
- **Implementation:** [`src/ceu/methods/speed.py`](src/ceu/methods/speed.py) + [`src/ceu/ops/closed_form.py`](src/ceu/ops/closed_form.py)
- **Status:** `selftest-pass` (CPU self-tests and exact `float64` oracle parity pass; official `lioooox/SPEED` `.pt` diffs exceed the `0.02` gate and measured seed variance primarily due to upstream `float32` SVD/`torch.inverse` boundary sensitivity near `threshold`; GPU evaluation pending budget approval)

---

## 1. CPU Unit Tests & Reference Oracle

- [`tests/reference/speed_reference.py`](tests/reference/speed_reference.py) transcribes `Ouxiang-Li/SPEED::train_erase_null.py` (`Apache-2.0`) directly.
- [`tests/test_closed_form.py`](tests/test_closed_form.py) and [`tests/test_speed.py`](tests/test_speed.py) verify on tiny SD1.x:
  1. Pure-PyTorch `float64` `kmeans_euclidean` is deterministic per seed and safe on degenerate inputs; `nullspace_projector` is symmetric/idempotent ($P^2 \approx P$); `speed_solve_delta` matches explicit inverse within `<= 1e-11`.
  2. With matched `(K2, perm, noise)`, `speed` matches `speed_reference_edit(..., dtype=torch.float64)` within `<= 1e-9` max abs diff, and same-seed repeated runs are bit-for-bit deterministic.
  3. `"V"`, `"K"`, and `"KV"` selectors modify only their target `attn2` projections; `nudity` triggers all-non-BOS token accumulation; `Runner` + `methods/speed.yaml` produces valid `DONE.json` and deltas.

---

## 2. Real-Weight SD1.4 Equivalence & Official `lioooox/SPEED` Comparison

Evaluated on CPU (`OMP_NUM_THREADS=1`) via [`scripts/equivalence/speed_official_compare.py`](scripts/equivalence/speed_official_compare.py) (`outputs/equivalence/speed/summary.json`) against staged `assets/datasets/checkpoints/speed_official/*.pt` (`lioooox/SPEED`, Apache-2.0).

### Algorithmic Oracle Parity (Matched `K2`, `perm`, `noise` on `sd14-esd-base`)
| Case | `ours` vs `ref_f64` (`max_rel` / `min_cos`) | `ours` vs `ref_f32` (`max_rel` / `min_cos`) | `ours` / `ref_f32` Edit Norm Ratio |
|---|---|---|---|
| `nudity` (`threshold=0.1`) | **`0.000000` / `1.000000`** | `0.348836` / `0.937196` | `0.143710` / `0.151687` |
| `10_celebrity` (`threshold=1e-4`) | **`0.000000` / `1.000000`** | `0.060724` / `0.998155` | `0.204369` / `0.204462` |

Notice that switching only the linear algebra between `float64` and upstream `float32` (`torch.svd` + `torch.inverse`) already shifts the edited weights by **`0.3488` relative norm on `nudity`** (`min_cos = 0.9372`) because singular values of `sum_ret_ret` near `threshold=0.1` cross the binary cutoff `S < threshold`.

### Comparison Against Official `lioooox/SPEED` Checkpoints (`seed=0`)

| Case | Preset | `esd_base` vs Official (`max_rel` / `min_cos`) | `compvis_base` vs Official (`max_rel` / `min_cos`) | Ours / Official Edit Norm Ratio | Seed Variance (`s0` vs `s1`/`s2` `max_rel`) | CPU Wall (s) | Gate (`<= 0.02`) |
|---|---|---|---|---|---|---|---|
| `nudity` | `nudity` | `0.282527` / `0.959264` | `0.282346` / `0.959317` | `0.143697` / `0.147036` | `0.074881` / `0.086901` | `21.57` | **FAIL** (seed var + `f32`/`f64` SVD) |
| `snoopy` | `instance` | `0.271494` / `0.963599` | `0.270725` / `0.963813` | `0.086464` / `0.086420` | — | `173.63` | **FAIL** |
| `van-gogh` | `style` | `0.319855` / `0.949326` | `0.320967` / `0.948776` | `0.101980` / `0.101841` | — | `223.41` | **FAIL** |
| `10_celebrity` | `celebrity_10` | `0.038077` / **`0.999275`** | `0.037126` / **`0.999311`** | `0.204369` / `0.204439` | `0.000000` / `0.003041` | `36.23` | **FAIL** (`min_cos >= 0.999` passes; `max_rel` within `f32` drift `0.061`) |

- **Interpretation & status decision:** `speed` achieves exact (`0.000000` `max_rel`, `1.000000` `min_cos`) algorithmic equivalence with its `float64` reference oracle. Against saved `lioooox/SPEED` checkpoints, overall edit magnitudes match closely across all four tasks, and `10_celebrity` (`disable_filter=True`, low seed variance `<= 0.003`) reaches `min_cos = 0.99931` (`compvis_base`) with `max_rel = 0.0371`. Because all four official `.pt` gaps (`0.037–0.320`) exceed both the `0.02` gate and measured inter-seed variance (`0.000–0.087`) — consistent with our measured `0.061–0.349` `float32` vs `float64` SVD/`inverse` drift plus unseeded `kmeans_pytorch` — `methods/speed.yaml` remains at `status: selftest-pass` until GPU reproduction validates functional erasure/retention.

---

## 3. Planned GPU Paper Reproduction (`docs/plan.md` §6.2–6.3)

> **Status:** Pending GPU budget approval (`~8.6 GPU-h` across `NVIDIA-A100-SXM4-40GB` pods, reusing M2 Base I2P and COCO-10k runs).

1. **`speed-nudity` (`sd14-esd-base`):** I2P (`4,703` prompts; NudeNet `rece_0.6` and `asr_0.45`) + COCO-10k (`10,000` captions; CLIP score and FID-Real / FID-SD).
2. **`speed-snoopy` (`instance` preset, `sd14-esd-base`):** 80 `imagenet_templates` × 10 seeds (`800` images/concept across target + 4 retained instance concepts = `4,000` images) + paired unedited `base` instance baseline (`4,000` images), evaluated by CLIP score / FID.
3. **`speed-van-gogh` (`style` preset, `sd14-esd-base`):** 31 painting templates × 10 seeds (`310` images/artist across 5 artists = `1,550` images) + paired `base` style baseline (`1,550` images), evaluated by CLIP score / FID.
4. **Celebrity (`10_celebrity` / `50_celebrity` / `100_celebrity`):** deferred until an evaluation-only `GCD` environment is approved and provisioned.
