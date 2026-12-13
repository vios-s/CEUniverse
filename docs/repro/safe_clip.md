# Safe-CLIP (`safe_clip`) — CEUniverse Reimplementation

- **Paper**: *Safe-CLIP: Removing NSFW Concepts from Vision-and-Language Models* (Poppi et al., ECCV 2024, `arXiv:2311.16254`)
- **Upstream reference**: `https://github.com/aimagelab/safe-clip` (`@a638c0a`, no LICENSE file)
- **Family & Output**: `text_encoder` (`sd_unet`)

## Method Summary
- Attaches PEFT LoRA (`k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`) to CLIP `text_encoder` and optimizes Safe-CLIP's 4 text-modality objectives: cosine redirection + contrastive InfoNCE redirection (`CLIPLoss_Positive`) toward safe anchor representations, paired with cosine + InfoNCE preservation relative to the frozen base encoder.
- Merges LoRA adapters via `merge_and_unload()` so standard `SDUNetBackbone.load_delta` restores edited `text_encoder` weights seamlessly.

## Validation
- **CPU parity (`tests/test_safe_clip.py`)**: Exact cosine + InfoNCE objective parity (`atol <= 1e-6`), finite gradients, `text_encoder` delta export, and strict `load_delta` round-trip verified on `tiny_sd`.
