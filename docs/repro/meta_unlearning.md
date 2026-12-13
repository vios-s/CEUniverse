# Meta-Unlearning (`meta_unlearning`) — CEUniverse Reimplementation

- **Paper**: *Meta-Unlearning on Diffusion Models: Preventing Relearning Unlearned Concepts* (Gao et al., 2024, `arXiv:2410.12777`)
- **Upstream reference**: `https://github.com/sail-sg/meta-unlearning` (`@5a2a760`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet`)

## Method Summary
- Couples primary ESD negative-guidance gradients on UNet weights with bi-level first-order meta-gradients: pre-relearning retain gradients (`gamma1`) minus post-relearning gradients (`gamma2`) evaluated after a simulated 1-step gradient descent on harmful latents.
- CEUniverse synthesizes `hrm`, `tgt`, and `irt` latent pools in memory via the frozen teacher UNet so runs execute self-contained from a `RunSpec` without external image datasets.

## Validation
- **CPU parity (`tests/test_meta_unlearning.py`)**: Exact gradient-accumulation parity (`atol <= 1e-7`) against `reference_combine_meta_gradients`, `Runner` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.
