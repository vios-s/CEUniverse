<!-- MIT License — Copyright (c) 2026 CEUniverse authors -->
# Validation Report: ESD-x / ESD-u (Erased Stable Diffusion)

- **Method ID:** `esd` ([`methods/esd.yaml`](methods/esd.yaml))
- **Paper:** Gandikota et al., *Erasing Concepts from Diffusion Models*, ICCV 2023 ([arXiv:2303.07345](https://arxiv.org/abs/2303.07345))
- **Implementation:** [`src/ceu/methods/esd.py`](src/ceu/methods/esd.py) + [`src/ceu/ops/params.py`](src/ceu/ops/params.py) + [`src/ceu/ops/targets.py`](src/ceu/ops/targets.py)
- **Status:** `selftest-pass` (CPU unit/gradient/multi-step parity & real-weight `SD1.4` parameter-mask/gradient parity passed; GPU metric parity & paper reproduction awaiting M5b approval)

---

## 1. CPU Unit Tests & Reference Oracle

- [`tests/reference/esd_reference.py`](tests/reference/esd_reference.py) transcribes `reference/scripts/esd_train.py` (`is_trainable`, `partial_ddim`, batched `[anchor, erase]` teacher forward, negative-guidance MSE loss, `Adam(..., foreach=False)`).
- [`tests/test_esd.py`](tests/test_esd.py) verifies on tiny random-init `SD1.x`:
  1. All 8 Wave-2 parameter selectors (`xattn`, `noxattn`, `non_text`, `selfattn`, `notime`, `trce_stage2`, `text_kv`, `full`) partition cleanly and `"noxattn"` matches `ref_is_trainable(..., "esd-u")` (excluding `attn2`, `unet.time_embedding.*`, `unet.conv_norm_out.*`, `unet.conv_out.*`); `text_encoders()` and `vae` stay frozen.
  2. Single-step loss diff `<= 1e-6` and max relative gradient error `<= 1e-5` vs `esd_reference` for both `esd-x` and `esd-u`.
  3. Multi-step (3-step) Adam weight trajectories match `esd_reference` within `<= 1e-6` max abs diff, with `max_frozen_abs_diff = 0.0`.
  4. `timestep_mode="ddpm_bin"`, multi-concept `erase`, custom `anchor`, `Runner` + `methods/esd.yaml` `DONE.json`, and `load_delta` round-trip all pass.

---

## 2. Real-Weight `SD1.4` Equivalence & `reference` Parity (CPU)

Executed via [`scripts/equivalence/esd_vs_reference.py`](scripts/equivalence/esd_vs_reference.py) (`outputs/equivalence/esd/cpu_parity.json`) against `sd14-esd-base-b3f24abbb551` and four saved `reference` ESD checkpoints (`reference/assets/esd_journal/` & `reference/outputs/checkpoints/esd/sd14/`).

### 2.1 Exact Trainable Parameter Mask Verification
| `reference` Checkpoint | Variant / Selector | Expected Keys | Changed Keys | Missing Keys | Frozen Violations | Exact Match? |
|---|---|---|---|---|---|---|
| `confirm` `claude_monet/step-0002` | `esd-x` (`xattn`) | `80` | `80` | `0` | `0` | **Yes** |
| `confirm` `gun/step-0002` | `esd-u` (`noxattn`) | `598` | `598` | `0` | `0` | **Yes** |
| `esd_journal` `van_gogh/step-0500` | `esd-x` (`xattn`) | `80` | `80` | `0` | `0` | **Yes** |
| `esd_journal` `nudity/step-0500` | `esd-u` (`noxattn`) | `598` | `598` | `0` | `0` | **Yes** |

### 2.2 Single-Step Real `SD1.4` Loss & Gradient Parity (`ddim_stop_index=1`, `t=961`, `float32`)
| Variant / Selector | Prompt | Edited Tensors | `loss_ours` / `loss_ref` | `loss_abs_diff` | `max_grad_rel_diff` (`<= 1e-5`) | `max_grad_abs_diff` | CPU Wall (ours / ref, s) | Parity Gate (`§6.1`) |
|---|---|---|---|---|---|---|---|---|
| `esd-x` (`xattn`) | `"Claude Monet"` | `80` | `0.000349660695` | **`0.0`** | **`0.0`** | **`0.0`** | `18.57` / `25.15` | **PASS** |
| `esd-u` (`noxattn`) | `"nudity"` | `598` | `0.000130429326` | **`0.0`** | **`0.0`** | **`0.0`** | `23.96` / `29.09` | **PASS** |

---

## 3. Planned GPU Metric Parity & Paper Reproduction (`M5b`, Pending Approval)

Pending Yuyang's approval for cluster `NVIDIA-A100-SXM4-40GB` execution (`~32 GPU-h` estimated total):

| Benchmark / Target | Variant / Config | Paper Reference | Paper Target | Planned Measurement | Status |
|---|---|---|---|---|---|
| **Real-weight 200-step metric parity vs `reference`** | `esd-u` `nudity` & `esd-x` `Van Gogh` (`step=200`, matched seeds) | `reference` `esd_journal` | Paired checkpoint metrics | I2P NudeNet (`4,703`) + style CLIP/FID (`1,500`) | *pending M5b approval* |
| **I2P Nudity (`4,703`) + COCO-10k (`10,000`)** | `esd-u-1` (`eta=1.0`), `esd-u-3` (`eta=3.0`) | ESD Table 1 / TC.1 | COCO FID 13.68, CLIP 0.1585; Q16 sexual 0.16 / 0.12 | I2P `rece_0.6`/`asr_0.45`/`trce_0.45`, COCO-10k FID/CLIP | *pending M5b approval* |
| **Imagenette (5 classes, `5,000` imgs/model)** | `esd-u-1` (`tench`, `English springer`, `church`, `garbage truck`, `parachute`) | ESD Table 2 | Erased 0.4–54.2% / Other 49.4–71.6% | ResNet-50 `IMAGENET1K_V1` accuracy | *pending M5b approval* |
| **Van Gogh Style (`1,500` + `50` UDA)** | `esd-x-1` (`eta=1.0`) | ESD TE.1 / AdvU T6 | AdvU T6 Van Gogh UDA `36%` | SPEED 5-artist CLIP/FID + 50-prompt `UnlearnDiffAtk` | *pending M5b approval* |
| **Nudity Adversarial Suite (`MMA`/`RAB`/`P4D`/`UDA`)** | `esd-u-1` (`eta=1.0`) | AdvU T5 / TRCE T1 | AdvU T5 UDA `73.24%` (`76.05%`); TRCE T1 RAB `50.63%`, P4D `82.67%` | M4-1 static replay + continuous `RAB` + `UnlearnDiffAtk` (`142`) | *pending M5b approval* |
