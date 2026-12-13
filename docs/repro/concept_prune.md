# ConceptPrune (`concept_prune`) — CEUniverse Reimplementation

- **Paper**: *ConceptPrune: Concept Editing in Diffusion Models via Skilled Neuron Pruning* (`arXiv:2405.19237`)
- **Upstream reference**: `https://github.com/roychavhan/ConceptPrune` (`@72927d9`, no LICENSE file)
- **Family & Output**: `closed_form` / `delta` (`sd_unet` `*.ff.net.2.weight`)

## Method Summary
- Computes post-`GEGLU` normalized activation column norms for erased target prompts and retained base prompts across spaced DDIM timesteps.
- Scores neuron weights via Wanda contrast $S_{\text{target}} - S_{\text{base}} = |W| (A_{\text{target}} - A_{\text{base}})$, thresholding top `skill_ratio` skilled entries present in $\ge \text{select\_steps}$ timesteps and zeroing them in `ff.net.2.weight`.

## Validation
- **CPU parity (`tests/test_concept_prune.py`)**: Exact boolean mask parity against `reference_wanda_prune_mask`, verified UNet zero count increase and strict `load_delta` round-trip on `tiny_sd`.
