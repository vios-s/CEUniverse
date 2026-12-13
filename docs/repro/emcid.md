# EMCID (`emcid`) — CEUniverse Reimplementation

- **Paper**: *Editing Massive Concepts in Text-to-Image Diffusion Models* (Xiong et al., ICLR 2024, `arXiv:2403.13807`)
- **Upstream reference**: `https://github.com/SilentView/EMCID` (`@10a392a`, MIT License)
- **Family & Output**: `closed_form` / `delta` (`sd_unet` CLIP `text_encoder` `mlp.fc2.weight`)

## Method Summary
- **Stage 1 (`compute_z`)**: Optimizes a bounded perturbation vector $\delta$ at layer `z_layer` aligning erased concept tokens toward the anchor/destination CLIP representation.
- **Stage 2**: Distributes the residual across target `mlp.fc2` layers via float64 normal equations $\Delta W = R (\lambda_{\text{mom2}} \Sigma_{\text{pres}} + K K^T)^{-1} K$ using in-memory empirical covariance over preserve prompts (zero external stat cache required).

## Validation
- **CPU parity (`tests/test_emcid.py`)**: Exact float64 normal-equation parity (`atol <= 1e-10`) against `reference_emcid_solve`, multi-concept delta export, and `load_delta` round-trip verified on `tiny_sd`.
