# Semantic Surgery (`semantic_surgery`) — CEUniverse Reimplementation

- **Paper**: *Semantic Surgery: Prompt-Level Concept Erasure via Inference-Time Token Editing* (`arXiv:2510.22851`)
- **Upstream reference**: `https://github.com/NiuYueH/Semantic-Surgery` (`@816dc9e`, MIT License)
- **Family & Output**: `inference_hook` / `hook_config` (`sd_unet`, zero model weight modifications)

## Method Summary
- Computes per-concept difference embeddings $\Delta_c = \bar{e}(c) - e_{\text{neutral}}$ and unit EOS direction vectors $u_c$.
- At inference time inside a reversible `backbone.text_encoder` forward hook, evaluates presence gates $\alpha_c = \sigma((s_c + \beta)/\gamma) \cdot \mathbb{I}[\cdot \ge \tau_\alpha]$ from cosine similarity $s_c = \cos(h_{\text{EOS}}, u_c)$ and subtracts $\sum_c \lambda \alpha_c \Delta_c$ from token hidden states.

## Validation
- **CPU parity (`tests/test_semantic_surgery.py`)**: Exact parity (`atol <= 1e-6`) against `reference_semantic_surgery_edit`, runtime `text_encoder` activation + exact hook removal verified on `tiny_sd`, and `Runner` `hook_config.json` export verified.
