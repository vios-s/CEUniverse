# SepME (`sepme`) — CEUniverse Reimplementation

- **Paper**: *SepME: Separable, Recoverable, and Sustainable Multi-Concept Erasure in Diffusion Models* (Zhao et al., ACM CCS 2024, `arXiv:2402.05947`)
- **Upstream reference**: `https://github.com/Con6924/SepME` (`@8596d7d`, no LICENSE file)
- **Family & Output**: `finetune` / `delta` (`sd_unet` `attn2.{to_k,to_v}.weight`)

## Method Summary
- Computes float64 SVD nullspace basis $B_c$ orthogonal to unconditional, anchor, preserve, and co-occurring concept embeddings (replacing upstream's slow symbolic `sympy` nullspace).
- Optimizes separable increments $\Delta W_c = P_c B_c$ minimizing inner-product directional alignment $\langle \epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing),\; \epsilon_0(x_t, c) - \epsilon_0(x_t, \varnothing) \rangle + \beta \|\Delta W\|_1$ across cross-attention K/V projections.

## Validation
- **CPU parity (`tests/test_sepme.py`)**: Exact nullspace orthogonality (`< 1e-11` residual on retain vectors), loss parity (`atol <= 1e-6`), multi-concept `Runner` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.
