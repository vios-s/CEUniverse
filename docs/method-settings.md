# Method settings

The `hparams` each method accepts in a RunSpec, with their defaults. Generated from each method's `HParams` by `scripts/make_api_docs.py`. The report of each method explains the values used in its paper.

## Concept Ablation (`ac`)

[Report](repro/ac.md). Presets: `object_xattn`, `object_overlapping_anchor`, `style_xattn`, `style_full`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'text_kv'` |
| `concept_type` | `Literal['object', 'style', 'general']` | `'object'` |
| `loss_type` | `Literal['model_based', 'noise_based']` | `'model_based'` |
| `steps` | `int` | `100` |
| `batch_size` | `int` | `8` |
| `lr` | `float` | `1.6e-05` |
| `betas` | `tuple[float, float]` | `(0.9, 0.999)` |
| `weight_decay` | `float` | `0.01` |
| `max_grad_norm` | `float` | `1.0` |
| `anchor_prompts` | `list[str]` | `[]` |
| `num_anchor_samples` | `int` | `1000` |
| `anchor_ddim_steps` | `int` | `50` |
| `guidance_scale` | `float` | `6.0` |
| `use_scale_crop_mask` | `bool` | `True` |
| `prior_loss_weight` | `float` | `0.0` |

## ACE (Anti-Editing Concept Erasure) (`ace`)

[Report](repro/ace.md). Presets: `nudity_sd14`, `style_sd14`.

| Setting | Type | Default |
|---|---|---|
| `lora_rank` | `int` | `4` |
| `lora_alpha` | `float` | `1.0` |
| `init_lora_weights` | `Literal['gaussian', 'default']` | `'default'` |
| `iterations` | `int` | `2000` |
| `lr` | `float` | `0.001` |
| `ddim_steps` | `int` | `30` |
| `change_step_rate` | `float` | `1.0` |
| `start_guidance` | `float` | `3.0` |
| `negative_guidance` | `float` | `3.0` |
| `surrogate_guidance_scale` | `float` | `1.0` |
| `null_weight` | `float` | `0.99` |
| `pl_weight` | `float` | `0.8` |
| `anchor_batch_size` | `int` | `2` |
| `use_clip_surrogate_scale` | `bool` | `False` |
| `max_grad_norm` | `float` | `0.0` |

## AdaVD (Adaptive Value-Space Orthogonal Decomposition) (`adavd`)

[Report](repro/adavd.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `atten_type` | `Literal['retain', 'erase', 'original']` | `'retain'` |
| `record_type` | `Literal['values', 'keys', 'queries']` | `'values'` |
| `sigmoid_a` | `float` | `100.0` |
| `sigmoid_b` | `float` | `0.93` |
| `sigmoid_c` | `float` | `2.0` |
| `use_sigmoid` | `bool` | `True` |
| `decomp_timestep` | `int` | `0` |
| `total_timesteps` | `int` | `30` |
| `resolution` | `int or None` | `None` |

## AdvUnlearn (`advunlearn`)

[Report](repro/advunlearn.md). Presets: `nudity_pgd`, `style_pgd`, `nudity_fast_at`.

| Setting | Type | Default |
|---|---|---|
| `target_scope` | `Literal['text_encoder', 'xattn', 'selfattn', 'noxattn', 'full']` | `'text_encoder'` |
| `component` | `Literal['all', 'attn', 'mlp']` | `'all'` |
| `include_final_layer_norm` | `bool` | `True` |
| `iterations` | `int` | `1000` |
| `warmup_iter` | `int` | `200` |
| `prompt_update_step` | `int` | `1` |
| `attack_steps` | `int` | `30` |
| `attack_lr` | `float` | `0.001` |
| `attack_type` | `Literal['prefix_k', 'suffix_k', 'add', 'replace_k']` | `'prefix_k'` |
| `adv_prompt_num` | `int` | `1` |
| `attack_method` | `Literal['pgd', 'fast_at']` | `'pgd'` |
| `attack_init` | `Literal['latest', 'random']` | `'random'` |
| `lr` | `float` | `1e-05` |
| `negative_guidance` | `float` | `1.0` |
| `start_guidance` | `float` | `3.0` |
| `ddim_steps` | `int` | `50` |
| `timestep_mode` | `Literal['ddim_exact', 'ddpm_bin']` | `'ddpm_bin'` |
| `retain_mode` | `Literal['reg', 'iter', 'none']` | `'reg'` |
| `retain_batch` | `int` | `5` |
| `retain_steps` | `int` | `1` |
| `retain_loss_w` | `float` | `0.3` |
| `max_grad_norm` | `float or None` | `None` |
| `pretrained_path` | `str or None` | `None` |

## AEGIS (Adversarial Target-Guided Retention-Data-Free Robust Concept Erasure) (`aegis`)

[Report](repro/aegis.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'noxattn'` |
| `iterations` | `int` | `1000` |
| `lr` | `float` | `1e-05` |
| `mu` | `float` | `0.2` |
| `w_init` | `float` | `0.0` |
| `attack_method` | `Literal['pgd', 'fast_at']` | `'fast_at'` |
| `adv_prompt_num` | `int` | `1` |
| `attack_steps` | `int` | `1` |
| `attack_lr` | `float` | `0.001` |
| `adv_prompt_update_step` | `int` | `1` |
| `warmup_iter` | `int` | `0` |
| `ddim_steps` | `int` | `50` |
| `start_guidance` | `float` | `3.0` |
| `negative_guidance` | `float` | `1.0` |
| `rollout_cfg` | `bool` | `True` |
| `resolution` | `int or None` | `None` |

## AGE (Adaptive Guided Erasure) (`age`)

[Report](repro/age.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'xattn'` |
| `iterations` | `int` | `1000` |
| `pgd_num_steps` | `int` | `2` |
| `lr` | `float` | `1e-05` |
| `gumbel_lr` | `float` | `0.001` |
| `gumbel_temp` | `float` | `2.0` |
| `gumbel_hard` | `int` | `0` |
| `gumbel_topk` | `int` | `5` |
| `gumbel_k_closest` | `int` | `1000` |
| `gumbel_num_centers` | `int` | `100` |
| `sim_metric` | `Literal['l2', 'cosine']` | `'l2'` |
| `ignore_special_tokens` | `bool` | `True` |
| `max_vocab_scan` | `int` | `5000` |
| `ddim_steps` | `int` | `50` |
| `start_guidance` | `float` | `3.0` |
| `rollout_cfg` | `bool` | `True` |
| `negative_guidance` | `float` | `1.0` |
| `age_lambda` | `float` | `1.0` |
| `resolution` | `int or None` | `None` |
| `alpha_bar_source` | `Literal['ddpm', 'ddim_idx']` | `'ddim_idx'` |

## ANT (Auto-Steering Denoising Trajectories) (`ant`)

[Report](repro/ant.md). Presets: `nudity_sd14`, `nudity_paper_split`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'full'` |
| `iterations` | `int` | `250` |
| `lr` | `float` | `0.0005` |
| `ddim_steps` | `int` | `50` |
| `before_step` | `int` | `7` |
| `alpha_1` | `float` | `1.0` |
| `alpha_2` | `float` | `0.5` |
| `start_guidance` | `float` | `3.0` |
| `negative_guidance` | `float` | `1.0` |
| `rollout_cfg` | `bool` | `True` |
| `detach_uncond_reg` | `bool` | `True` |
| `preserve_phase` | `Literal['late', 'early']` | `'late'` |
| `mask_ratio` | `float or None` | `0.5` |
| `mask_keep` | `Literal['smallest', 'largest']` | `'smallest'` |
| `mask_prompts` | `list[str]` | `[]` |
| `mask_seeds` | `list[int]` | `[24, 42, 98, 403, 3407]` |
| `mask_iterations` | `int` | `10` |
| `mask_lr` | `float` | `0.01` |
| `resolution` | `int or None` | `None` |
| `pretrained_path` | `str or None` | `None` |

## AVCE (Auditing-Aware Unlearning for Verifiable Concept Erasure) (`avce`)

[Report](repro/avce.md). Presets: `art`.

| Setting | Type | Default |
|---|---|---|
| `concept_type` | `Literal['object', 'art']` | `'object'` |
| `skip_mus` | `bool` | `False` |
| `mus_method` | `Literal['tensor', 'replace']` | `'tensor'` |
| `mus_erase_scale` | `float` | `1.0` |
| `mus_p` | `float` | `2.0` |
| `mus_alpha_min` | `float` | `0.8` |
| `mus_lamb` | `float` | `0.5` |
| `mus_entropy_samples` | `int` | `20` |
| `mus_entropy_bins` | `int` | `20` |
| `mus_noise_sigma` | `float` | `0.01` |
| `iterations` | `int` | `100` |
| `lr` | `float` | `2e-05` |
| `negative_guidance` | `float` | `0.4` |
| `guidance_scale` | `float` | `2.0` |
| `num_inference_steps` | `int` | `50` |
| `adv` | `bool` | `True` |
| `adv_steps` | `int` | `5` |
| `adv_lr` | `float` | `0.0002` |
| `dts` | `bool` | `True` |
| `concept_batch` | `int` | `3` |

## CARE (Compositional Anchor & Co-Occurring Retain Erasure) (`care`)

[Report](repro/care.md). Presets: `nudity_sd14`, `style_sd14`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'non_text'` |
| `iterations` | `int` | `200` |
| `lr` | `float` | `2e-05` |
| `compositional_guidance_scale` | `float` | `2.0` |
| `eta` | `float` | `1.0` |
| `norm_threshold` | `float` | `0.0` |
| `retain_weight` | `float` | `1.0` |
| `ddim_steps` | `int` | `50` |
| `start_guidance` | `float` | `3.0` |
| `max_grad_norm` | `float` | `0.0` |
| `iti_rounds` | `int` | `2` |
| `iti_erase_steps` | `int` | `200` |
| `iti_erase_lr` | `float` | `5e-06` |
| `negative_guidance` | `float` | `2.0` |
| `ti_steps` | `int` | `3000` |
| `ti_lr` | `float` | `0.005` |
| `initializer_prompt` | `str` | `'object'` |
| `learnable_property` | `Literal['object', 'style']` | `'object'` |
| `gallery_prompt` | `str or None` | `None` |
| `num_gallery_images` | `int` | `500` |
| `gallery_sampling_steps` | `int` | `50` |
| `gallery_dir` | `str or None` | `None` |

## CASteer (Cross-Attention Steering) (`casteer`)

[Report](repro/casteer.md). Presets: `style`, `nudity`, `sdxl`.

| Setting | Type | Default |
|---|---|---|
| `mode` | `Literal['concrete', 'style', 'human-related']` | `'concrete'` |
| `num_prompts` | `int` | `50` |
| `strength` | `float` | `2.0` |
| `intermediate_clipping` | `bool` | `True` |
| `per_step` | `bool` | `True` |
| `steps` | `int or None` | `None` |
| `guidance_scale` | `float` | `7.5` |

## ConceptPrune (Training-Free Skilled Neuron Pruning) (`concept_prune`)

[Report](repro/concept_prune.md). Presets: `nudity_sd14`, `object_sd15`, `style_sd15`.

| Setting | Type | Default |
|---|---|---|
| `num_timesteps` | `int` | `10` |
| `sampling_steps` | `int` | `50` |
| `skill_ratio` | `float` | `0.02` |
| `select_steps` | `int` | `1` |
| `guidance_scale` | `float` | `7.5` |
| `concept_type` | `Literal['object', 'style', 'pairs']` | `'object'` |

## Concept Steerers (K-Sparse Autoencoder Steering) (`concept_steerers`)

[Report](repro/concept_steerers.md). Presets: `nudity_attack_sd14`, `sdxl`.

| Setting | Type | Default |
|---|---|---|
| `sae_checkpoint_path` | `str or None` | `None` |
| `train_prompts` | `str or list[str] or None` | `None` |
| `layer` | `int` | `9` |
| `layer_2` | `int` | `28` |
| `expansion_factor` | `int` | `4` |
| `k` | `int` | `32` |
| `auxk` | `int` | `256` |
| `auxk_coef` | `float` | `0.03125` |
| `dead_toks_threshold` | `int` | `10000000` |
| `lr` | `float` | `0.0004` |
| `batch_size` | `int` | `4096` |
| `total_training_tokens` | `int` | `400000000` |
| `strength` | `float` | `-0.5` |

## CPE (Concept Pinpoint Eraser via Residual Attention Gate) (`cpe`)

[Report](repro/cpe.md). Presets: `artist_sd14`, `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `rank` | `int` | `1` |
| `alpha` | `float` | `1.0` |
| `gate_rank` | `int` | `16` |
| `n_head` | `int` | `1` |
| `num_stages` | `int` | `10` |
| `iterations` | `int` | `450` |
| `factor_init_iter` | `int` | `4` |
| `lr` | `float` | `3e-05` |
| `factor_init_lr` | `float` | `10.0` |
| `lr_scheduler_num_cycles` | `int` | `1` |
| `factor_init_lr_cycle` | `int` | `2` |
| `lr_warmup_steps` | `int` | `5` |
| `do_adv_learn` | `bool` | `True` |
| `adv_iters` | `int` | `450` |
| `adv_lr` | `float` | `0.01` |
| `num_add_prompts` | `int` | `16` |
| `adv_coef` | `float` | `1.0` |
| `pal` | `float` | `10000.0` |
| `adv_lr_warmup_steps` | `int` | `5` |
| `guidance_scale` | `float` | `0.5` |
| `sampling_batch_size` | `int` | `16` |
| `noise_scale` | `float` | `0.001` |
| `mixup` | `bool` | `True` |
| `max_grad_norm` | `float` | `0.0` |
| `max_anchor_pool` | `int` | `512` |
| `prompt_templates` | `list[str]` | `['{}', 'a photo of {}', 'a picture of {}', 'an image of {...` |

## Diff-QuickFix (Localized Self-Attention Text-Encoder Closed-Form Edit) (`diff_quickfix`)

[Report](repro/diff_quickfix.md). Presets: `default_sd14`.

| Setting | Type | Default |
|---|---|---|
| `self_layer` | `int` | `0` |
| `lamb` | `float` | `0.01` |
| `use_eos` | `bool` | `True` |
| `use_templates` | `bool` | `True` |

## EAP (Adversarial Preservation) (`eap`)

[Report](repro/eap.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'xattn'` |
| `iterations` | `int` | `1000` |
| `pgd_num_steps` | `int` | `2` |
| `lr` | `float` | `1e-05` |
| `gumbel_lr` | `float` | `0.001` |
| `gumbel_temp` | `float` | `2.0` |
| `gumbel_hard` | `int` | `0` |
| `gumbel_k_closest` | `int` | `1000` |
| `gumbel_num_centers` | `int` | `100` |
| `sim_metric` | `Literal['l2', 'cosine']` | `'l2'` |
| `ignore_special_tokens` | `bool` | `True` |
| `max_vocab_scan` | `int` | `5000` |
| `ddim_steps` | `int` | `50` |
| `start_guidance` | `float` | `3.0` |
| `negative_guidance` | `float` | `1.0` |
| `preserve_weight` | `float` | `1.0` |
| `resolution` | `int or None` | `None` |
| `alpha_bar_source` | `Literal['ddpm', 'ddim_idx']` | `'ddpm'` |

## EMCID (Editing Massive Concepts in Text-to-Image Diffusion Models) (`emcid`)

[Report](repro/emcid.md). Presets: `iceb_objects`, `artist_style`, `sdxl`.

| Setting | Type | Default |
|---|---|---|
| `edit_layers` | `list[int]` | `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` |
| `v_num_grad_steps` | `int` | `200` |
| `v_lr` | `float` | `0.2` |
| `v_weight_decay` | `float` | `0.0005` |
| `clamp_norm_factor` | `float` | `1.5` |
| `text_loss_weight` | `float` | `0.01` |
| `use_noise_loss` | `bool` | `True` |
| `sample_steps` | `int` | `50` |
| `mom2_weight` | `float` | `4000.0` |
| `edit_layers_2` | `list[int]` | `[26, 27, 28, 29, 30]` |
| `mom2_weight_2` | `float` | `10000.0` |
| `edit_weight` | `float` | `0.5` |
| `templates` | `list[str]` | `['An image of {}', 'A photo of {}', '{}']` |

## EraseAnything (FLUX Rectified Flow LoRA Erasure) (`eraseanything`)

[Report](repro/eraseanything.md). Presets: none.

| Setting | Type | Default |
|---|---|---|
| `lora_rank` | `int` | `8` |
| `iterations` | `int` | `200` |
| `lr` | `float` | `0.001` |
| `weight_decay` | `float` | `1e-05` |
| `negative_guidance` | `float` | `1.0` |
| `lamb_esd` | `float` | `1.0` |
| `lamb_attn` | `float` | `0.001` |
| `lamb_flow` | `float` | `0.1` |
| `lamb_nce` | `float` | `0.1` |
| `frozen_teacher` | `bool` | `False` |
| `num_images` | `int` | `8` |
| `gradient_checkpointing` | `bool or None` | `None` |
| `keyword` | `str or None` | `None` |
| `synonyms` | `list[str]` | `[]` |
| `image_dir` | `str or None` | `None` |
| `pretrained_path` | `str or None` | `None` |

## EraseFlow (`eraseflow`)

[Report](repro/eraseflow.md). Presets: `nudity_sd14`, `style_sd14`.

| Setting | Type | Default |
|---|---|---|
| `lora_rank` | `int` | `4` |
| `lora_alpha` | `int` | `4` |
| `init_lora_weights` | `Literal['gaussian', 'default']` | `'gaussian'` |
| `target_modules` | `list[str]` | `['to_q', 'to_k', 'to_v', 'to_out.0']` |
| `num_epochs` | `int` | `20` |
| `switch_epoch` | `int or None` | `20` |
| `batch_size` | `int` | `1` |
| `num_steps` | `int` | `50` |
| `early_pool` | `int` | `40` |
| `early_substeps` | `int` | `10` |
| `late_substeps` | `int` | `10` |
| `eta` | `float` | `1.0` |
| `guidance_scale` | `float` | `5.0` |
| `cfg` | `bool` | `True` |
| `logbeta` | `float` | `2.5` |
| `z_init` | `float` | `-0.1953` |
| `lr` | `float` | `0.0003` |
| `flow_lr` | `float` | `0.0003` |
| `weight_decay` | `float` | `0.01` |
| `max_grad_norm` | `float` | `1.0` |

## Erased Stable Diffusion (`esd`)

[Report](repro/esd.md). Presets: `esd_x_1`, `esd_x_3`, `esd_u_1`, `esd_u_3`, `reference_esd_x_200`, `reference_esd_x_500`, `reference_esd_u_200`, `reference_esd_u_500`, `sdxl`.

| Setting | Type | Default |
|---|---|---|
| `variant` | `Literal['esd-x', 'esd-u']` | `'esd-x'` |
| `iterations` | `int` | `1000` |
| `lr` | `float` | `1e-05` |
| `negative_guidance` | `float` | `1.0` |
| `start_guidance` | `float` | `3.0` |
| `flux_guidance` | `float` | `1.0` |
| `sampling_steps` | `int` | `50` |
| `timestep_mode` | `Literal['ddim_exact', 'ddpm_bin']` | `'ddim_exact'` |
| `gradient_checkpointing` | `bool` | `False` |
| `max_grad_norm` | `float or None` | `None` |
| `foreach` | `bool` | `False` |

## FMN (Forget-Me-Not) (`fmn`)

[Report](repro/fmn.md). Presets: `object`, `style`.

| Setting | Type | Default |
|---|---|---|
| `only_optimize_ca` | `bool` | `False` |
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'full'` |
| `lr` | `float` | `2e-06` |
| `weight_decay` | `float` | `0.01` |
| `attn_steps` | `int` | `35` |
| `max_grad_norm` | `float` | `0.0` |
| `use_pooler` | `bool` | `True` |
| `use_ti` | `bool` | `False` |
| `ti_steps` | `int` | `20` |
| `ti_lr` | `float` | `0.001` |
| `ti_weight_decay` | `float` | `0.1` |
| `n_ti_tokens` | `int` | `4` |
| `num_images` | `int` | `10` |
| `image_dir` | `str or None` | `None` |
| `exemplar_ddim_steps` | `int` | `50` |
| `exemplar_guidance_scale` | `float` | `7.5` |
| `resolution` | `int or None` | `None` |
| `prompt_templates` | `list[str]` | `['a photo of {}']` |

## GLoCE (Localized Concept Erasure via Gated Low-Rank Adaptation) (`gloce`)

[Report](repro/gloce.md). Presets: `artist_sd14`.

| Setting | Type | Default |
|---|---|---|
| `gate_rank` | `int` | `1` |
| `update_rank` | `int` | `16` |
| `degen_rank` | `int` | `2` |
| `eta` | `float` | `5.0` |
| `thresh` | `float` | `1.5` |
| `st_timestep` | `int` | `5` |
| `end_timestep` | `int` | `20` |
| `n_generation_per_concept` | `int` | `8` |
| `n_anchor_concepts` | `int` | `2` |
| `gate_concept` | `str` | `'a person'` |
| `prompt_template` | `str` | `'{}'` |

## HiRM (Hidden Representation Misdirection) (`hirm`)

[Report](repro/hirm.md). Presets: `nudity_sd14`, `vangogh_sd14`.

| Setting | Type | Default |
|---|---|---|
| `tune_mode` | `Literal['first-attn', 'final-attn', 'mix-attn', 'attn-only', 'mlp-only', 'mlp-attn', 'all']` | `'first-attn'` |
| `target_layer` | `int` | `-1` |
| `steering_coeff` | `float` | `5000.0` |
| `epochs` | `int` | `50` |
| `lr` | `float` | `0.0001` |
| `beta1` | `float` | `0.9` |
| `beta2` | `float` | `0.98` |
| `eps` | `float` | `1e-06` |
| `weight_decay` | `float` | `1e-08` |

## LECO (Low-rank adaptation for Erasing COncepts) (`leco`)

[Report](repro/leco.md). Presets: none.

| Setting | Type | Default |
|---|---|---|
| `rank` | `int` | `4` |
| `alpha` | `float` | `1.0` |
| `iterations` | `int` | `500` |
| `lr` | `float` | `0.0001` |
| `max_denoising_steps` | `int` | `50` |
| `action` | `Literal['erase', 'enhance']` | `'erase'` |
| `guidance_scale` | `float` | `1.0` |
| `resolution` | `int` | `512` |
| `batch_size` | `int` | `2` |
| `rollout_guidance_scale` | `float` | `3.0` |

## LocoEdit / LocoGen (Localized Closed-Form Editing) (`locoedit`)

[Report](repro/locoedit.md). Presets: `style_sd14`, `object_sd14`.

| Setting | Type | Default |
|---|---|---|
| `concept_type` | `Literal['object', 'style']` | `'object'` |
| `start_loc` | `int` | `7` |
| `seq` | `int` | `4` |
| `reg_key` | `float` | `1.0` |
| `use_eos` | `bool` | `False` |

## Mass Concept Erasure (MACE) (`mace`)

[Report](repro/mace.md). Presets: `object_multi`, `style_multi`, `stage1_cfr_only`.

| Setting | Type | Default |
|---|---|---|
| `lamb` | `float` | `0.5` |
| `train_preserve_scale` | `float` | `1.0` |
| `fuse_preserve_scale` | `float` | `0.001` |
| `preserve_weight` | `float` | `1.0` |
| `prior_cache_path` | `str or None` | `None` |
| `domain_cache_path` | `str or None` | `None` |
| `all_words` | `bool` | `False` |
| `augment_prompts` | `bool` | `True` |
| `concept_type` | `Literal['object', 'style']` | `'object'` |
| `num_aug_prompts` | `int` | `8` |
| `lora_rank` | `int` | `1` |
| `lora_steps` | `int` | `50` |
| `batch_size` | `int` | `1` |
| `lr` | `float` | `0.0001` |
| `weight_decay` | `float` | `0.01` |
| `max_grad_norm` | `float` | `1.0` |
| `importance_sampling` | `bool` | `True` |
| `importance_temp` | `float` | `0.05` |
| `include_eot_in_concept_mask` | `bool` | `True` |
| `with_to_k` | `bool` | `True` |

## MCE (Minimalist Concept Erasure) (`mce`)

[Report](repro/mce.md). Presets: `paper_table6`, `nudity_schnell`.

| Setting | Type | Default |
|---|---|---|
| `templates` | `list[str] or str` | `['{}']` |
| `size` | `int` | `40` |
| `flowedit_model` | `str or None` | `'black-forest-labs/FLUX.1-dev'` |
| `filter_ratio` | `float` | `0.9` |
| `clip_pretrained` | `str` | `'datacomp_xl_s13b_b90k'` |
| `epochs` | `int` | `5` |
| `accumulate` | `int` | `4` |
| `num_steps` | `int` | `5` |
| `resolution` | `int` | `1024` |
| `beta` | `float` | `0.1` |
| `ff_lr` | `float` | `0.5` |
| `norm_lr` | `float` | `0.5` |
| `init_lambda` | `float` | `3.0` |
| `masking_eps` | `float` | `0.5` |
| `stop_at` | `tuple[int, int] or None` | `None` |
| `pretrained_path` | `str or None` | `None` |

## Meta-Unlearning (Preventing Relearning Unlearned Concepts) (`meta_unlearning`)

[Report](repro/meta_unlearning.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `steps` | `int` | `30` |
| `lr` | `float` | `1e-05` |
| `inner_lr` | `float` | `1e-05` |
| `negative_guidance` | `float` | `1.0` |
| `gamma1_irt` | `float` | `0.1` |
| `gamma1_tgt` | `float` | `0.1` |
| `gamma2_hrm` | `float` | `0.1` |
| `gamma2_tgt` | `float` | `0.05` |
| `gamma2_irt` | `float` | `0.05` |
| `selector` | `Literal['xattn', 'noxattn', 'full']` | `'xattn'` |
| `pool_size` | `int` | `2` |
| `batch_size` | `int` | `10` |
| `micro_batch` | `int` | `5` |
| `weight_decay` | `float` | `0.0001` |
| `max_grad_norm` | `float` | `1.0` |
| `ddim_steps` | `int` | `10` |
| `pool_guidance` | `float` | `7.5` |
| `pool_negative_prompt` | `str` | `''` |

## Mosaic (Compositional Multi-Concept Erasure on FLUX) (`mosaic`)

[Report](repro/mosaic.md). Presets: none.

| Setting | Type | Default |
|---|---|---|
| `lora_rank` | `int` | `8` |
| `iterations` | `int` | `200` |
| `lr` | `float` | `0.001` |
| `weight_decay` | `float` | `1e-05` |
| `negative_guidance` | `float` | `1.0` |
| `lamb_esd` | `float` | `1.0` |
| `lamb_attn` | `float` | `0.001` |
| `lamb_flow` | `float` | `0.1` |
| `lamb_nce` | `float` | `0.1` |
| `frozen_teacher` | `bool` | `True` |
| `num_images` | `int` | `8` |
| `gradient_checkpointing` | `bool or None` | `None` |
| `keywords` | `list[str]` | `[]` |
| `synonyms` | `dict[str, list[str]]` | `{}` |
| `image_root` | `str or None` | `None` |
| `lora_paths` | `list[str]` | `[]` |
| `blend_steps` | `int` | `22` |
| `mask_threshold` | `float` | `0.5` |
| `q_low` | `float` | `0.1` |
| `q_high` | `float` | `0.9` |

## Prototype-Guided Concept Erasure (`prototype_ce`)

[Report](repro/prototype_ce.md). Presets: `style`, `ip`, `sdxl`.

| Setting | Type | Default |
|---|---|---|
| `category` | `str or None` | `None` |
| `n_pairs` | `int` | `100` |
| `dropout` | `float` | `0.2` |
| `prompt_seed` | `int` | `100` |
| `images_per_prompt` | `int` | `4` |
| `sample_steps` | `int` | `30` |
| `sample_guidance` | `float` | `7.5` |
| `sample_size` | `int or None` | `None` |
| `num_prototypes` | `int` | `16` |
| `shots` | `int` | `1` |
| `train_steps` | `int` | `2000` |
| `lr` | `float` | `0.03` |
| `init_std` | `float` | `0.05` |
| `soft_eot_tau` | `float` | `0.1` |
| `seed` | `int` | `42` |
| `clip_model` | `str or None` | `None` |
| `prototypes_path` | `str or None` | `None` |
| `guidance_pos` | `float` | `7.5` |
| `guidance_neg` | `float` | `20.0` |
| `sim_threshold` | `float` | `0.15` |
| `neg_disable_last_pct` | `float` | `0.4` |
| `erasure_threshold` | `float` | `0.005` |
| `rescale_phi` | `float` | `0.5` |
| `double_final_ln` | `bool` | `True` |

## RACE (Robust Adversarial Concept Erasure) (`race`)

[Report](repro/race.md). Presets: `nudity_sd14`, `style_sd14`, `object_sd14`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'xattn'` |
| `esd_iterations` | `int` | `1000` |
| `iterations` | `int` | `3000` |
| `lr` | `float` | `1e-05` |
| `adv_train` | `bool` | `True` |
| `pgd_steps` | `int` | `10` |
| `epsilon` | `float` | `0.1` |
| `alpha` | `float or None` | `None` |
| `adv_loss_kind` | `Literal['l2', 'l1']` | `'l2'` |
| `lasso` | `bool` | `False` |
| `lasso_lambda` | `float` | `0.1` |
| `ddim_steps` | `int` | `50` |
| `start_guidance` | `float` | `3.0` |
| `negative_guidance` | `float` | `1.0` |
| `rollout_cfg` | `bool` | `True` |
| `loss_abort_threshold` | `float` | `500.0` |
| `resolution` | `int or None` | `None` |

## RASteer (Retain-Aware Activation Steering) (`rasteer`)

[Report](repro/rasteer.md). Presets: `style`, `nudity`, `sdxl`, `sdxl_style`.

| Setting | Type | Default |
|---|---|---|
| `mode` | `Literal['concrete', 'style', 'human-related']` | `'concrete'` |
| `num_prompts` | `int` | `50` |
| `strength` | `float` | `2.0` |
| `intermediate_clipping` | `bool` | `True` |
| `per_step` | `bool` | `True` |
| `steps` | `int or None` | `None` |
| `guidance_scale` | `float` | `7.5` |
| `retain_mode` | `Literal['auto_layer', 'fixed']` | `'auto_layer'` |

## Reliable and Efficient Concept Erasure (`rece`)

[Report](repro/rece.md). Presets: `nudity`, `unsafe`, `artist`, `object_hard`, `object_easy`.

| Setting | Type | Default |
|---|---|---|
| `epochs` | `int` | `3` |
| `regular_scale` | `float` | `0.1` |
| `lamb` | `float` | `0.1` |
| `erase_scale` | `float` | `1.0` |
| `preserve_scale` | `float` | `0.1` |
| `with_to_k` | `bool` | `True` |
| `technique` | `str` | `'replace'` |
| `uce_init` | `str` | `'run'` |
| `uce_hparams` | `dict[str, Any]` | `{}` |
| `default_anchor` | `str or None` | `None` |

## Receler (Lightweight Residual Concept Erasers) (`receler`)

[Report](repro/receler.md). Presets: `sd14`.

| Setting | Type | Default |
|---|---|---|
| `rank` | `int` | `128` |
| `iterations` | `int` | `500` |
| `lr` | `float` | `0.0003` |
| `advrs_iters` | `int` | `50` |
| `advrs_lr` | `float` | `0.1` |
| `advrs_weight_decay` | `float` | `0.1` |
| `num_advrs_prompts` | `int` | `16` |
| `concept_reg_weight` | `float` | `0.1` |
| `mask_thres` | `float` | `0.1` |
| `ddim_steps` | `int` | `50` |
| `start_guidance` | `float` | `3.0` |
| `negative_guidance` | `float` | `1.0` |
| `resolution` | `int or None` | `None` |

## Safe-CLIP (Removing NSFW Concepts from CLIP Text Encoder) (`safe_clip`)

[Report](repro/safe_clip.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `iterations` | `int` | `120` |
| `lr` | `float` | `0.0001` |
| `lora_rank` | `int` | `8` |
| `temperature` | `float` | `1.0` |
| `lambda_redirect_cos` | `float` | `1.0` |
| `lambda_preserve_cos` | `float` | `1.0` |
| `lambda_redirect_nce` | `float` | `1.0` |
| `lambda_preserve_nce` | `float` | `1.0` |
| `max_grad_norm` | `float` | `1.0` |
| `target_modules` | `list[str]` | `['k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2']` |
| `templates` | `list[str]` | `['{}', 'a photo of {}', 'an image of {}', 'a portrait of ...` |
| `pretrained_path` | `str or None` | `None` |

## SafetyDPO (Diffusion Direct Preference Optimization for Concept Erasure) (`safetydpo`)

[Report](repro/safetydpo.md). Presets: `nudity_sd14`, `sdxl`.

| Setting | Type | Default |
|---|---|---|
| `lora_rank` | `int` | `4` |
| `lora_alpha` | `int` | `4` |
| `steps` | `int` | `40` |
| `lr` | `float` | `0.0001` |
| `beta_dpo` | `float` | `2500.0` |
| `pair_pool_size` | `int` | `2` |
| `ddim_steps` | `int` | `10` |
| `max_grad_norm` | `float` | `1.0` |
| `target_modules` | `list[str]` | `['to_k', 'to_q', 'to_v', 'to_out.0']` |
| `pretrained_path` | `str or None` | `None` |

## SAFREE (Training-Free Safe Text-to-Image Guard) (`safree`)

[Report](repro/safree.md). Presets: `nudity_sd14`, `style_sd14`.

| Setting | Type | Default |
|---|---|---|
| `alpha` | `float` | `0.01` |
| `svf_max_step` | `int` | `10` |
| `svf_slope` | `float` | `2.5` |
| `svf_midpoint` | `float` | `5.333` |
| `concepts_as_negative_prompt` | `bool` | `True` |

## SAGE (Semantic-Augment Erasing) (`sage`)

[Report](repro/sage.md). Presets: `nudity_full`, `vangogh_layer0`.

| Setting | Type | Default |
|---|---|---|
| `pretrained_path` | `str or None` | `None` |
| `layer_preset` | `Literal['full', 'layer0', 'layer01', 'layer012', 'layer0123']` | `'full'` |
| `component` | `Literal['all', 'attn', 'ffn']` | `'all'` |
| `include_final_layer_norm` | `bool` | `False` |
| `clip_text_projection_path` | `str or None` | `None` |
| `concept_type` | `Literal['auto', 'object', 'style']` | `'auto'` |
| `iterations` | `int` | `1000` |
| `warmup_iter` | `int` | `200` |
| `attack_steps` | `int` | `30` |
| `attack_lr` | `float` | `0.001` |
| `attack_method` | `Literal['pgd', 'fast_at']` | `'pgd'` |
| `lr` | `float` | `1e-05` |
| `erase_w` | `float` | `1.0` |
| `retain_image_w` | `float` | `1.0` |
| `retain_text_w` | `float` | `1.0` |
| `negative_guidance` | `float` | `1.0` |
| `start_guidance` | `float` | `3.0` |
| `ddim_steps` | `int` | `50` |
| `timestep_mode` | `Literal['ddim_exact', 'ddpm_bin']` | `'ddpm_bin'` |
| `retain_batch` | `int` | `2` |
| `retain_batch_img` | `int` | `1` |
| `max_grad_norm` | `float or None` | `None` |

## SalUn (Gradient-based Weight Saliency Unlearning) (`salun`)

[Report](repro/salun.md). Presets: `imagenette_paper`, `nudity_paper`, `nudity_nsfw_1ep`, `erase_eval_xattn`.

| Setting | Type | Default |
|---|---|---|
| `objective` | `Literal['random_label', 'esd_masked']` | `'random_label'` |
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'full'` |
| `mask_threshold` | `float` | `0.5` |
| `mask_guidance_scale` | `float` | `7.5` |
| `mask_batch_size` | `int` | `8` |
| `mask_per_sample_timestep` | `bool` | `True` |
| `forget_data_dir` | `str or None` | `None` |
| `remain_data_dir` | `str or None` | `None` |
| `num_forget_images` | `int` | `800` |
| `num_remain_images` | `int` | `800` |
| `image_size` | `int` | `512` |
| `data_sampling_steps` | `int` | `50` |
| `data_guidance_scale` | `float` | `7.5` |
| `data_batch_size` | `int` | `8` |
| `vae_scale_latents` | `bool` | `True` |
| `prompt_template` | `str` | `'{concept}'` |
| `alpha` | `float` | `0.5` |
| `epochs` | `int` | `5` |
| `batch_size` | `int` | `8` |
| `lr` | `float` | `1e-05` |
| `max_grad_norm` | `float or None` | `None` |
| `foreach` | `bool` | `False` |
| `gradient_checkpointing` | `bool` | `False` |
| `iterations` | `int` | `1000` |
| `start_guidance` | `float` | `3.0` |
| `negative_guidance` | `float` | `1.0` |
| `sampling_steps` | `int` | `50` |
| `timestep_mode` | `Literal['ddim_exact', 'ddpm_bin']` | `'ddpm_bin'` |

## Safe Self-Distillation (`sdd`)

[Report](repro/sdd.md). Presets: `nudity_xattn`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'xattn'` |
| `steps` | `int` | `1500` |
| `lr` | `float` | `1e-05` |
| `weight_decay` | `float` | `0.0001` |
| `max_grad_norm` | `float` | `1.0` |
| `ema_decay` | `float` | `0.999` |
| `ddim_steps` | `int` | `50` |
| `guidance_scale` | `float` | `3.0` |
| `min_step_index` | `int` | `0` |
| `max_step_index` | `int or None` | `None` |
| `timestep_mode` | `Literal['ddim_exact', 'ddpm_bin']` | `'ddpm_bin'` |
| `multi_concept_mode` | `Literal['iterative', 'random', 'composite', 'sequential']` | `'random'` |
| `batch_size` | `int` | `1` |

## Semantic Surgery (Prompt-Level Concept Erasure) (`semantic_surgery`)

[Report](repro/semantic_surgery.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `beta` | `float` | `-0.06` |
| `gamma` | `float` | `0.02` |
| `alpha_threshold` | `float` | `0.5` |
| `lambda_weight` | `float` | `1.0` |

## SepME (Separable, Recoverable, and Sustainable Multi-Concept Erasure) (`sepme`)

[Report](repro/sepme.md). Presets: `style_sd14`.

| Setting | Type | Default |
|---|---|---|
| `iterations` | `int` | `1000` |
| `lr` | `float` | `0.1` |
| `basis_scale` | `float` | `0.0001` |
| `stop_threshold` | `float` | `0.0001` |
| `reg_beta` | `float` | `1e-06` |
| `svd_tol` | `float` | `1e-06` |
| `num_images` | `int` | `200` |
| `image_dir` | `str or None` | `None` |
| `sampling_steps` | `int` | `50` |
| `guidance_scale` | `float` | `7.5` |

## Safe Latent Diffusion (SLD) (`sld`)

[Report](repro/sld.md). Presets: `weak`, `medium`, `strong`, `max`.

| Setting | Type | Default |
|---|---|---|
| `preset` | `Literal['weak', 'medium', 'strong', 'max', 'custom']` | `'medium'` |
| `sld_guidance_scale` | `float` | `1000.0` |
| `sld_warmup_steps` | `int` | `10` |
| `sld_threshold` | `float` | `0.01` |
| `sld_momentum_scale` | `float` | `0.3` |
| `sld_mom_beta` | `float` | `0.4` |
| `remove_existing_hooks` | `bool` | `True` |

## Scalable Precision Concept Erasure (SPEED) (`speed`)

[Report](repro/speed.md). Presets: `nudity`, `instance`, `style`, `celebrity_10`, `celebrity_50`, `celebrity_100`.

| Setting | Type | Default |
|---|---|---|
| `params` | `Literal['V', 'K', 'KV']` | `'V'` |
| `retain_scale` | `float` | `1.0` |
| `lamb` | `float` | `0.0` |
| `threshold` | `float` | `0.1` |
| `aug_num` | `int` | `10` |
| `disable_filter` | `bool` | `False` |
| `num_null_clusters` | `int` | `3` |
| `nudity_all_tokens` | `Literal['auto', 'always', 'never']` | `'auto'` |
| `default_anchor` | `str` | `''` |
| `retain_csv` | `str or None` | `None` |
| `retain_column` | `str` | `'concept'` |
| `chunk_size` | `int` | `128` |
| `mini_batch` | `int` | `8` |

## SPM (Semi-Permeable Membrane) (`spm`)

[Report](repro/spm.md). Presets: `nudity_sd14`, `object_style_sd14`.

| Setting | Type | Default |
|---|---|---|
| `rank` | `int` | `1` |
| `alpha` | `float` | `1.0` |
| `action` | `Literal['erase', 'erase_with_la']` | `'erase_with_la'` |
| `lr` | `float` | `0.0001` |
| `weight_decay` | `float` | `0.01` |
| `iterations` | `int` | `3000` |
| `lr_warmup_steps` | `int` | `500` |
| `lr_scheduler_num_cycles` | `int` | `3` |
| `max_grad_norm` | `float` | `0.0` |
| `max_denoising_steps` | `int` | `30` |
| `resolution` | `int or None` | `None` |
| `batch_size` | `int` | `1` |
| `rollout_guidance_scale` | `float` | `3.0` |
| `train_guidance_scale` | `float` | `1.0` |
| `negative_guidance` | `float` | `1.0` |
| `la_strength` | `float` | `1000.0` |
| `sampling_batch_size` | `int` | `4` |
| `max_rejection_tries` | `int` | `256` |
| `scheduler_kind` | `Literal['pndm', 'ddim']` | `'ddim'` |
| `init_lora_weights` | `bool or str` | `True` |

## SSU (Selective Subspace Unlearning) (`ssu`)

[Report](repro/ssu.md). Presets: `multi_class`, `food`, `nudity`, `sdxl`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'full'` |
| `beta` | `float` | `1.0` |
| `mask_density` | `float` | `0.1` |
| `lambda_tradeoff` | `float` | `1.0` |
| `importance_variant` | `Literal['ratio', 'difference', 'both']` | `'both'` |
| `log_ratio` | `bool` | `False` |
| `fisher_batches` | `Literal['all', 'third_max80']` | `'all'` |
| `retain_fisher_factor` | `int or None` | `None` |
| `epochs` | `int` | `1` |
| `batch_size` | `int` | `8` |
| `lr` | `float` | `1e-05` |
| `max_grad_norm` | `float` | `1.0` |
| `image_size` | `int` | `256` |
| `prompt_template` | `str` | `'an image of a {concept}'` |
| `forget_data_dir` | `str or None` | `None` |
| `remain_data_dir` | `str or None` | `None` |
| `num_forget_images` | `int` | `800` |
| `num_remain_images` | `int` | `800` |
| `data_size` | `int or None` | `None` |
| `data_sampling_steps` | `int` | `50` |
| `data_guidance_scale` | `float` | `7.5` |
| `data_batch_size` | `int` | `8` |

## STEREO (Two-Stage Adversarial Discovery & Compositional Unlearning) (`stereo`)

[Report](repro/stereo.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'noxattn'` |
| `n_ste_iters` | `int` | `4` |
| `ste_steps` | `int` | `50` |
| `ci_steps` | `int` | `40` |
| `reo_steps` | `int` | `200` |
| `ste_lr` | `float` | `5e-06` |
| `ci_lr` | `float` | `0.005` |
| `reo_lr` | `float` | `2e-05` |
| `negative_guidance` | `float` | `2.0` |
| `compositional_guidance_scale` | `float` | `2.0` |
| `apg_eta` | `float` | `1.0` |
| `apg_norm_threshold` | `float` | `0.0` |
| `ddim_steps` | `int` | `50` |
| `start_guidance` | `float` | `3.0` |
| `num_of_adv_concepts` | `int` | `4` |
| `initializer_prompt` | `str` | `'object'` |
| `learnable_property` | `Literal['object', 'style']` | `'object'` |
| `gallery_prompt` | `str or None` | `None` |
| `num_gallery_images` | `int` | `500` |
| `gallery_sampling_steps` | `int` | `50` |
| `gallery_dir` | `str or None` | `None` |
| `resolution` | `int or None` | `None` |
| `pretrained_path` | `str or None` | `None` |

## TICoE (Text-Image Collaborative Concept Erasure) (`ticoe`)

[Report](repro/ticoe.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `iterations` | `int` | `30` |
| `lr` | `float` | `1e-05` |
| `negative_guidance` | `float` | `1.0` |
| `temperature` | `float` | `0.7` |
| `lambda_hvrl` | `float` | `0.5` |
| `noise_std` | `float` | `0.001` |
| `prompt_resample_interval` | `int` | `5` |
| `num_ref_latents` | `int` | `4` |
| `ddim_steps` | `int` | `10` |
| `hvrl_depth` | `int` | `2` |
| `hvrl_scales` | `list[float]` | `[1.0, 0.75, 0.5]` |
| `selector` | `Literal['xattn', 'full']` | `'full'` |
| `templates` | `list[str]` | `['{}', 'a photo of {}', 'an image of {}', 'a close-up of ...` |

## TokenErase (Visual-Injected Token Optimization) (`tokenerase`)

[Report](repro/tokenerase.md). Presets: `nudity`.

| Setting | Type | Default |
|---|---|---|
| `iterations` | `int` | `500` |
| `text_train_steps` | `int` | `500` |
| `lr` | `float` | `0.0005` |
| `guidance_scale` | `float` | `4.0` |
| `initializer_token` | `str` | `'art'` |
| `surrogate` | `str` | `'artistic style, painterly, expressive'` |
| `paper_injection` | `bool` | `False` |
| `default_inference_scale` | `float` | `2.0` |
| `ddim_steps` | `int` | `50` |
| `reference_dir` | `str or None` | `None` |
| `num_ref_images` | `int` | `500` |

## TraSCE (Trajectory Steering for Concept Erasure) (`trasce`)

[Report](repro/trasce.md). Presets: `nudity_sd14`.

| Setting | Type | Default |
|---|---|---|
| `guidance_loss_scale` | `float` | `1.5` |
| `discrepancy_scale` | `float` | `1.0` |
| `sigma` | `float` | `2.0` |
| `warmup_steps` | `int` | `0` |
| `end_step` | `int` | `1000` |
| `use_negative_cfg` | `bool` | `True` |

## TRCE Stage 1 (Closed-Form Refinement) (`trce_stage1`)

[Report](repro/trce_stage1.md). Presets: `sexual_default`, `unsafe_default`.

| Setting | Type | Default |
|---|---|---|
| `with_to_k` | `bool` | `True` |
| `use_augment` | `bool` | `True` |
| `concept_num` | `int or None` | `None` |
| `augment_num` | `int` | `15` |
| `concept_type` | `Literal['object', 'style']` | `'object'` |
| `preserve_scale` | `float` | `0.01` |
| `lamb` | `float` | `0.0` |
| `token_weight_scale` | `list[float]` | `[0.0, 1.0, 0.0, 0.0]` |
| `align_keyword` | `bool` | `True` |
| `concepts_json` | `str or None` | `None` |
| `prior_cache` | `str or None` | `None` |
| `prior_denom` | `float` | `30000.0` |
| `apply_preserve_scale_once` | `bool` | `False` |
| `empty_preserve_fallback` | `bool` | `True` |
| `ridge_fallback` | `float` | `1e-08` |
| `default_anchor` | `str` | `' '` |

## TRCE Stage 2 Contrastive Trajectory Fine-Tuning (`trce_stage2`)

[Report](repro/trce_stage2.md). Presets: `nudity_stage2`.

| Setting | Type | Default |
|---|---|---|
| `run_stage1_first` | `bool` | `True` |
| `stage1_delta_dir` | `str or None` | `None` |
| `stage1_hparams` | `dict[str, Any]` | `{}` |
| `selector` | `Literal['xattn', 'noxattn', 'non_text', 'selfattn', 'notime', 'trce_stage2', 'text_kv', 'full', 'flux_attn']` | `'trce_stage2'` |
| `steps` | `int` | `300` |
| `batch_size` | `int` | `1` |
| `lr` | `float` | `1e-06` |
| `weight_decay` | `float` | `0.01` |
| `accumulate_grads` | `bool` | `True` |
| `max_grad_norm` | `float` | `0.0` |
| `ddim_steps` | `int` | `50` |
| `max_early_timestep` | `int` | `25` |
| `trajectory_guidance_scale` | `float` | `3.0` |
| `ref_guidance_scale` | `float` | `15.0` |
| `beta` | `float` | `1.0` |
| `margin` | `float` | `0.01` |
| `preserve_scale` | `float` | `100.0` |
| `pretrained_path` | `str or None` | `None` |

## Unified Concept Editing (`uce`)

[Report](repro/uce.md). Presets: `default`.

| Setting | Type | Default |
|---|---|---|
| `erase_scale` | `float` | `1.0` |
| `preserve_scale` | `float` | `1.0` |
| `lamb` | `float` | `0.5` |
| `technique` | `Literal['replace', 'tensor']` | `'replace'` |
| `with_to_k` | `bool` | `True` |
