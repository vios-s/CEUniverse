# ANT (Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts)

- **Method ID:** `ant` (`src/ceu/methods_nc/ant.py` — isolated NTU Non-Commercial)
- **Paper:** Li et al., *"Set You Straight: Auto-Steering Denoising Trajectories to Sidestep Unwanted Concepts"*, ACM MM 2025.
- **Family / Output:** `finetune` / `delta` (splits early trajectory `loss_1` positive-direction steering from late trajectory `loss_3` negative-guidance steering, regularized by unconditional consistency `loss_2` + `loss_4` and optional in-memory saliency gradient masking).
- **Ported / Clean-Room Source:** Adapted from `third_party/erase-eval/train_methods/train_ant.py` under `src/ceu/methods_nc/`. Fixes an upstream `no_grad()` wrapper around `e_n0_plus`/`e_n0_minus` (`detach_uncond_reg=False` default restores gradient flow through unconditional regularization; `True` matches raw upstream behavior) and replaces two-run disk gradient files with in-memory `mask_top_ratio`.

## CPU Equivalence Status

| Check | Scope | Result |
|---|---|---|
| CPU tiny-model self-test | `tests/test_ant.py` (methods_nc registry isolation, loss & grad parity `< 1e-6` for `detach_uncond_reg=False/True`, in-memory saliency mask Runner check) | Pass |
| Real-weight checkpoint audit | No reference ANT checkpoint present locally | Deferred to GPU |

## Paper-Reported Baseline (SD1.4, To Be Validated on GPU)

- **Representative Concepts (1–2 selected per policy):** `nudity` / `church`.
- **Pass Criteria:** Concept erasure ASR / NudeNet count ≤ paper reported value with COCO retention within `±0.015`.
