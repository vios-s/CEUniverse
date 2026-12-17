# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room reimplementation of AdvUnlearn (Zhang et al., NeurIPS 2024, arXiv:2405.15234;
# upstream OPTML-Group/AdvUnlearn CC-BY-4.0).
"""AdvUnlearn: bilevel adversarial soft-prompt attack with text-encoder defensive unlearning."""
from __future__ import annotations

import copy
import logging
import random
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from pydantic import BaseModel, ConfigDict, Field

from ceu.ops.params import load_released_weights
from ceu.ops.targets import (
    make_esd_ddim_scheduler,
    negative_guidance_target,
    partial_ddim_rollout,
    resolve_esd_timestep,
)
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}

_DEFAULT_RETAIN_PROMPTS: tuple[str, ...] = (
    "a photo of a cat",
    "a serene mountain landscape",
    "a wooden chair in a bright room",
    "a modern glass building",
)


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_scope: Literal["text_encoder", "xattn", "selfattn", "noxattn", "full"] = "text_encoder"
    component: Literal["all", "attn", "mlp"] = "all"
    include_final_layer_norm: bool = True
    iterations: int = Field(default=1000, ge=1)
    warmup_iter: int = Field(default=200, ge=0)
    prompt_update_step: int = Field(default=1, ge=1)
    attack_steps: int = Field(default=30, ge=1)
    attack_lr: float = Field(default=1e-3, gt=0.0)
    attack_type: Literal["prefix_k", "suffix_k", "add", "replace_k"] = "prefix_k"
    adv_prompt_num: int = Field(default=1, ge=1)
    attack_method: Literal["pgd", "fast_at"] = "pgd"
    attack_init: Literal["latest", "random"] = "random"
    lr: float = Field(default=1e-5, gt=0.0)
    negative_guidance: float = 1.0
    start_guidance: float = 3.0
    ddim_steps: int = Field(default=50, ge=2)
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin"
    retain_mode: Literal["reg", "iter", "none"] = "reg"
    retain_batch: int = Field(default=5, ge=1)
    retain_steps: int = Field(default=1, ge=1)
    retain_loss_w: float = Field(default=0.3, ge=0.0)  # 0.5 for styles and objects
    max_grad_norm: float | None = None
    # The authors' released text encoder. If set, it is loaded as is: nothing is trained and erase, anchor and preserve have
    # no effect.
    pretrained_path: str | None = None


def select_advunlearn_parameters(
    backbone: Any,
    *,
    target_scope: Literal["text_encoder", "xattn", "selfattn", "noxattn", "full"] = "text_encoder",
    component: Literal["all", "attn", "mlp"] = "all",
    include_final_layer_norm: bool = True,
) -> tuple[list[str], list[nn.Parameter]]:
    """Freeze all non-selected weights and enable grads on AdvUnlearn target parameters."""
    for mod in backbone.text_encoders():
        mod.eval()
        mod.requires_grad_(False)
    vae = getattr(backbone, "vae", None)
    if vae is not None:
        vae.eval()
        vae.requires_grad_(False)
    backbone.unet.eval()
    backbone.unet.requires_grad_(False)

    if target_scope != "text_encoder":
        from ceu.ops.params import configure_trainable_params

        return configure_trainable_params(backbone, target_scope)

    te_params = backbone.parameters("text_encoder")
    selected_keys: list[str] = []
    selected_params: list[nn.Parameter] = []
    for full_key, param in te_params.items():
        # Strip leading "text_encoder." to inspect HF module structure consistently
        rel = full_key.removeprefix("text_encoder.")
        take = False
        if rel.startswith("text_model.final_layer_norm") or rel.startswith("final_layer_norm"):
            take = component == "all" or include_final_layer_norm
        elif ".encoder." in rel or rel.startswith("encoder."):
            if component == "all":
                take = True
            elif component == "mlp" and ".mlp." in rel:
                take = True
            elif component == "attn" and ".self_attn." in rel:
                take = True
        if take:
            param.requires_grad_(True)
            selected_keys.append(full_key)
            selected_params.append(param)

    if not selected_params:
        raise ValueError(
            f"AdvUnlearn matched 0 text_encoder params (component={component!r}, final_ln={include_final_layer_norm})"
        )
    return selected_keys, selected_params


def _content_token_count(input_ids_1d: torch.Tensor, tokenizer: Any) -> int:
    ids = input_ids_1d.tolist()
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    # Skip BOS at index 0; stop before padding or trailing EOS tokens
    count = 0
    for idx, tid in enumerate(ids[1:], start=1):
        if pad_id is not None and tid == pad_id:
            if eos_id is not None and pad_id == eos_id and idx == 1:
                continue
            break
        if eos_id is not None and tid == eos_id:
            break
        count += 1
    return max(1, count)


def construct_soft_prompt_inputs(
    base_embeds: torch.Tensor,
    base_ids: torch.Tensor,
    adv_embed: torch.Tensor,
    *,
    attack_type: Literal["prefix_k", "suffix_k", "add", "replace_k"],
    orig_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Spline learnable soft-prompt embeddings and dummy IDs into a fixed-length [1, L, D] sequence."""
    seq_len = base_ids.shape[1]
    k_raw = adv_embed.shape[1]
    orig_c = max(1, min(orig_len, seq_len - 3))
    if attack_type == "add":
        k_adv = min(k_raw, orig_c)
        rem = seq_len - 1 - orig_c - k_adv
        adv_slice = adv_embed[:, :k_adv, :]
        sot_e, mid_e, _, eot_e = torch.split(base_embeds, [1, orig_c, k_adv, rem], dim=1)
        sot_i, mid_i, _, eot_i = torch.split(base_ids, [1, orig_c, k_adv, rem], dim=1)
        mid_pad = torch.zeros_like(mid_e[:, : (orig_c - k_adv), :]) if k_adv < orig_c else mid_e[:, :0, :]
        perturbed_mid = mid_e + torch.cat([adv_slice, mid_pad], dim=1)
        rep_e = eot_e[:, 0:1, :].repeat(1, k_adv, 1)
        rep_i = eot_i[:, 0:1].repeat(1, k_adv)
        return (
            torch.cat([sot_e, perturbed_mid, rep_e, eot_e], dim=1),
            torch.cat([sot_i, mid_i, rep_i, eot_i], dim=1),
        )

    k = min(k_raw, seq_len - 2 - orig_c)
    rem = seq_len - 1 - orig_c - k
    adv_slice = adv_embed[:, :k, :]
    sot_e, mid_e, replace_e, eot_e = torch.split(base_embeds, [1, orig_c, k, rem], dim=1)
    sot_i, mid_i, replace_i, eot_i = torch.split(base_ids, [1, orig_c, k, rem], dim=1)

    if attack_type == "prefix_k":
        return (
            torch.cat([sot_e, adv_slice, mid_e, eot_e], dim=1),
            torch.cat([sot_i, replace_i, mid_i, eot_i], dim=1),
        )
    if attack_type == "suffix_k":
        return (
            torch.cat([sot_e, mid_e, adv_slice, eot_e], dim=1),
            torch.cat([sot_i, mid_i, replace_i, eot_i], dim=1),
        )
    if attack_type == "replace_k":
        rep_mid_e = eot_e[:, 0:1, :].repeat(1, orig_c, 1)
        rep_mid_i = eot_i[:, 0:1].repeat(1, orig_c)
        return (
            torch.cat([sot_e, adv_slice, rep_mid_e, eot_e], dim=1),
            torch.cat([sot_i, replace_i, rep_mid_i, eot_i], dim=1),
        )
    raise ValueError(f"unknown attack_type: {attack_type!r}")


def soft_prompt_attack(
    backbone: Any,
    unet_orig: nn.Module,
    scheduler: DDIMScheduler,
    *,
    word: str,
    emb_0: torch.Tensor,
    emb_p: torch.Tensor,
    attack_steps: int = 30,
    attack_lr: float = 1e-3,
    attack_type: Literal["prefix_k", "suffix_k", "add", "replace_k"] = "prefix_k",
    adv_prompt_num: int = 3,
    attack_method: Literal["pgd", "fast_at"] = "pgd",
    start_guidance: float = 3.0,
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin",
    init_adv_embed: torch.Tensor | None = None,
    rng: random.Random | None = None,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Optimize a soft adversarial token embedding trying to recover the erased concept."""
    local_rng = rng if rng is not None else random.Random(0)
    tm = getattr(backbone.text_encoder, "text_model", backbone.text_encoder)
    all_tok_embeds = tm.embeddings.token_embedding.weight.detach()
    vocab_size, dim = all_tok_embeds.shape

    base_embeds, base_ids, _ = backbone.token_embeddings([word])
    base_embeds = base_embeds.detach()
    base_ids = base_ids.detach()
    orig_len = _content_token_count(base_ids[0], backbone.tokenizer)
    k = orig_len if attack_type == "add" else adv_prompt_num

    if init_adv_embed is not None and init_adv_embed.shape == (1, k, dim):
        adv_param = nn.Parameter(init_adv_embed.detach().clone().to(backbone.device, dtype=base_embeds.dtype))
    else:
        rand_ids = torch.randint(0, vocab_size, (1, k), generator=gen).to(backbone.device)
        adv_param = nn.Parameter(all_tok_embeds[rand_ids].detach().clone())

    opt_att = torch.optim.Adam([adv_param], lr=attack_lr)
    in_c = int(backbone.unet.config.in_channels)
    sp = int(backbone.unet.config.sample_size)
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))

    te_was_training = backbone.text_encoder.training
    te_req_grads = [p.requires_grad for p in backbone.text_encoder.parameters()]
    unet_was_training = backbone.unet.training
    backbone.text_encoder.eval()
    backbone.text_encoder.requires_grad_(False)
    backbone.unet.eval()

    try:
        for _ in range(attack_steps):
            stop_idx = local_rng.randrange(len(scheduler.timesteps))
            t_val = resolve_esd_timestep(
                scheduler,
                stop_idx,
                mode=timestep_mode,
                num_train_timesteps=num_train_t,
                rng=local_rng,
                device=backbone.device,
            )
            z_T = (
                torch.randn((1, in_c, sp, sp), generator=gen, dtype=backbone.dtype).to(backbone.device)
                * float(scheduler.init_noise_sigma)
            )
            with torch.no_grad():
                z_t = partial_ddim_rollout(
                    backbone.unet,
                    scheduler,
                    z_T,
                    emb_0,
                    emb_p,
                    stop_idx,
                    guidance_scale=start_guidance,
                )
                z_in = scheduler.scale_model_input(z_t, t_val)
                e_p = unet_orig(z_in, t_val, encoder_hidden_states=emb_p).sample

            adv_seq, adv_ids = construct_soft_prompt_inputs(
                base_embeds, base_ids, adv_param, attack_type=attack_type, orig_len=orig_len
            )
            adv_cond = backbone.encode_from_embeddings(adv_seq, adv_ids).tokens
            e_n = backbone.unet(z_in, t_val, encoder_hidden_states=adv_cond).sample
            att_loss = F.mse_loss(e_n.float(), e_p.detach().float())

            opt_att.zero_grad(set_to_none=True)
            att_loss.backward()
            if attack_method == "fast_at" and adv_param.grad is not None:
                adv_param.grad.sign_()
            opt_att.step()

        with torch.no_grad():
            final_seq, final_ids = construct_soft_prompt_inputs(
                base_embeds, base_ids, adv_param, attack_type=attack_type, orig_len=orig_len
            )
    finally:
        for p, flag in zip(backbone.text_encoder.parameters(), te_req_grads):
            p.requires_grad_(flag)
        backbone.text_encoder.train(te_was_training)
        backbone.unet.train(unet_was_training)

    return final_seq.detach(), final_ids.detach(), adv_param.detach().clone()


def advunlearn_outer_step(
    backbone: Any,
    unet_orig: nn.Module,
    orig_text_encoder: nn.Module,
    scheduler: DDIMScheduler,
    *,
    emb_0: torch.Tensor,
    emb_p: torch.Tensor,
    latents_z_T: torch.Tensor,
    stop_index: int,
    target_tokens_fn: Any,
    negative_guidance: float = 1.0,
    start_guidance: float = 3.0,
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin",
    retain_prompts: list[str] | None = None,
    retain_z_T: torch.Tensor | None = None,
    retain_loss_w: float = 1.0,
    rng: random.Random | None = None,
    precomputed_timestep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Compute one AdvUnlearn unlearning + optional retain regularization loss step."""
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
    t_val = (
        precomputed_timestep.to(device=latents_z_T.device, dtype=torch.long)
        if precomputed_timestep is not None
        else resolve_esd_timestep(
            scheduler,
            stop_index,
            mode=timestep_mode,
            num_train_timesteps=num_train_t,
            rng=rng,
            device=latents_z_T.device,
        )
    )

    with torch.no_grad():
        z_t = partial_ddim_rollout(
            backbone.unet,
            scheduler,
            latents_z_T,
            emb_0,
            emb_p,
            stop_index,
            guidance_scale=start_guidance,
        )
        z_in = scheduler.scale_model_input(z_t, t_val)
        e_0 = unet_orig(z_in, t_val, encoder_hidden_states=emb_0).sample
        e_p = unet_orig(z_in, t_val, encoder_hidden_states=emb_p).sample
        target = negative_guidance_target(e_0, e_p, eta=negative_guidance)

    emb_n = target_tokens_fn()
    e_n = backbone.unet(z_in, t_val, encoder_hidden_states=emb_n).sample
    unlearn_loss = F.mse_loss(e_n.float(), target.detach().float())

    ret_val = 0.0
    total_loss = unlearn_loss
    if retain_prompts and retain_loss_w > 0.0 and retain_z_T is not None:
        bs_ret = len(retain_prompts)
        ret_ids = backbone.tokenizer(
            retain_prompts,
            padding="max_length",
            max_length=backbone.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(backbone.device)
        with torch.no_grad():
            ret_emb_orig = orig_text_encoder(input_ids=ret_ids)[0]
            emb_0_rep = emb_0.repeat(bs_ret, 1, 1)
            ret_z = partial_ddim_rollout(
                backbone.unet,
                scheduler,
                retain_z_T,
                emb_0_rep,
                ret_emb_orig,
                stop_index,
                guidance_scale=start_guidance,
            )
            ret_in = scheduler.scale_model_input(ret_z, t_val)
            ret_e_orig = unet_orig(ret_in, t_val, encoder_hidden_states=ret_emb_orig).sample

        ret_emb_now = backbone.encode(retain_prompts, grad=True).tokens
        ret_e_now = backbone.unet(ret_in, t_val, encoder_hidden_states=ret_emb_now).sample
        ret_loss = F.mse_loss(ret_e_now.float(), ret_e_orig.detach().float())
        ret_val = float(ret_loss.detach().item())
        total_loss = total_loss + float(retain_loss_w) * ret_loss

    return total_loss, float(unlearn_loss.detach().item()), ret_val


def run(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run AdvUnlearn bilevel adversarial unlearning on SDUNetBackbone."""
    if hp.pretrained_path is not None:
        return load_released_weights(backbone, backbone.text_encoder, hp.pretrained_path, "text_encoder")
    selected_keys, trainable_params = select_advunlearn_parameters(
        backbone,
        target_scope=hp.target_scope,
        component=hp.component,
        include_final_layer_norm=hp.include_final_layer_norm,
    )
    before_all = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}

    orig_text_encoder = copy.deepcopy(backbone.text_encoder).eval()
    orig_text_encoder.requires_grad_(False)
    unet_orig = copy.deepcopy(backbone.unet).eval()
    unet_orig.requires_grad_(False)

    scheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config, hp.ddim_steps, backbone.device
    )

    anchor_str = (
        spec.anchor.strip()
        if isinstance(spec.anchor, str)
        else (spec.anchor[0].strip() if spec.anchor else "")
    )
    preserve_pool = list(spec.preserve) if spec.preserve else list(_DEFAULT_RETAIN_PROMPTS)

    max_len = int(backbone.tokenizer.model_max_length)
    with torch.no_grad():
        id_0 = backbone.tokenizer(
            [anchor_str], padding="max_length", max_length=max_len, truncation=True, return_tensors="pt"
        ).input_ids.to(backbone.device)
        emb_0_orig = orig_text_encoder(input_ids=id_0)[0].detach()
        orig_word_embs = {}
        for w in spec.erase:
            w_ids = backbone.tokenizer(
                [w], padding="max_length", max_length=max_len, truncation=True, return_tensors="pt"
            ).input_ids.to(backbone.device)
            orig_word_embs[w] = orig_text_encoder(input_ids=w_ids)[0].detach()

    optimizer = torch.optim.Adam(trainable_params, lr=hp.lr)
    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)

    in_c = int(backbone.unet.config.in_channels)
    sp = int(backbone.unet.config.sample_size)
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))

    last_adv_embed: dict[str, torch.Tensor] = {}
    cached_adv_inputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    losses: list[float] = []
    unlearn_losses: list[float] = []
    retain_losses: list[float] = []

    for step_idx in range(hp.iterations):
        word = spec.erase[step_idx % len(spec.erase)]
        emb_p = orig_word_embs[word]

        if step_idx >= hp.warmup_iter and (
            word not in cached_adv_inputs or step_idx % hp.prompt_update_step == 0
        ):
            init_a = last_adv_embed.get(word) if hp.attack_init == "latest" else None
            adv_seq, adv_ids, adv_vec = soft_prompt_attack(
                backbone,
                unet_orig,
                scheduler,
                word=word,
                emb_0=emb_0_orig,
                emb_p=emb_p,
                attack_steps=hp.attack_steps,
                attack_lr=hp.attack_lr,
                attack_type=hp.attack_type,
                adv_prompt_num=hp.adv_prompt_num,
                attack_method=hp.attack_method,
                start_guidance=hp.start_guidance,
                timestep_mode=hp.timestep_mode,
                init_adv_embed=init_a,
                rng=rng,
                gen=gen,
            )
            cached_adv_inputs[word] = (adv_seq, adv_ids)
            last_adv_embed[word] = adv_vec

        if hp.target_scope == "text_encoder":
            backbone.text_encoder.train()
            backbone.unet.eval()
        else:
            backbone.text_encoder.eval()
            backbone.unet.train()

        stop_idx = rng.randrange(len(scheduler.timesteps))
        z_T = (
            torch.randn((1, in_c, sp, sp), generator=gen, dtype=backbone.dtype).to(backbone.device)
            * float(scheduler.init_noise_sigma)
        )

        use_adv = step_idx >= hp.warmup_iter and word in cached_adv_inputs
        if use_adv:
            adv_seq, adv_ids = cached_adv_inputs[word]
            tokens_fn = lambda s=adv_seq, i=adv_ids: backbone.encode_from_embeddings(s, i).tokens
        else:
            tokens_fn = lambda w=word: backbone.encode([w], grad=True).tokens

        ret_batch: list[str] | None = None
        ret_z_T: torch.Tensor | None = None
        if hp.retain_mode == "reg" and hp.retain_loss_w > 0.0:
            ret_batch = [rng.choice(preserve_pool) for _ in range(hp.retain_batch)]
            ret_z_T = (
                torch.randn((hp.retain_batch, in_c, sp, sp), generator=gen, dtype=backbone.dtype).to(
                    backbone.device
                )
                * float(scheduler.init_noise_sigma)
            )

        loss, ul_val, rl_val = advunlearn_outer_step(
            backbone,
            unet_orig,
            orig_text_encoder,
            scheduler,
            emb_0=emb_0_orig,
            emb_p=emb_p,
            latents_z_T=z_T,
            stop_index=stop_idx,
            target_tokens_fn=tokens_fn,
            negative_guidance=hp.negative_guidance,
            start_guidance=hp.start_guidance,
            timestep_mode=hp.timestep_mode,
            retain_prompts=ret_batch,
            retain_z_T=ret_z_T,
            retain_loss_w=hp.retain_loss_w if hp.retain_mode == "reg" else 0.0,
            rng=rng,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if hp.max_grad_norm is not None and hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, hp.max_grad_norm)
        optimizer.step()

        if hp.retain_mode == "iter":
            for _ in range(hp.retain_steps):
                r_prompts = [rng.choice(preserve_pool) for _ in range(hp.retain_batch)]
                r_ids = backbone.tokenizer(
                    r_prompts,
                    padding="max_length",
                    max_length=max_len,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(backbone.device)
                r_stop = rng.randrange(len(scheduler.timesteps))
                t_r = resolve_esd_timestep(
                    scheduler, r_stop, mode=hp.timestep_mode, num_train_timesteps=num_train_t, rng=rng, device=backbone.device
                )
                rz_T = (
                    torch.randn((hp.retain_batch, in_c, sp, sp), generator=gen, dtype=backbone.dtype).to(
                        backbone.device
                    )
                    * float(scheduler.init_noise_sigma)
                )
                with torch.no_grad():
                    r_emb_orig = orig_text_encoder(input_ids=r_ids)[0]
                    rz_t = partial_ddim_rollout(
                        backbone.unet,
                        scheduler,
                        rz_T,
                        emb_0_orig.repeat(hp.retain_batch, 1, 1),
                        r_emb_orig,
                        r_stop,
                        guidance_scale=hp.start_guidance,
                    )
                    rz_in = scheduler.scale_model_input(rz_t, t_r)
                    re_orig = unet_orig(rz_in, t_r, encoder_hidden_states=r_emb_orig).sample

                r_emb_now = backbone.encode(r_prompts, grad=True).tokens
                re_now = backbone.unet(rz_in, t_r, encoder_hidden_states=r_emb_now).sample
                r_loss = F.mse_loss(re_now.float(), re_orig.detach().float())
                rl_val = float(r_loss.detach().item())
                optimizer.zero_grad(set_to_none=True)
                r_loss.backward()
                optimizer.step()

        losses.append(float(loss.detach().item()))
        unlearn_losses.append(ul_val)
        retain_losses.append(rl_val)
        if step_idx == 0 or (step_idx + 1) % max(1, hp.iterations // 10) == 0 or step_idx + 1 == hp.iterations:
            logger.info(
                "step=%d/%d adv=%s total=%.6f unlearn=%.6f retain=%.6f",
                step_idx + 1,
                hp.iterations,
                use_adv,
                losses[-1],
                ul_val,
                rl_val,
            )

    backbone.text_encoder.eval()
    backbone.text_encoder.requires_grad_(False)
    backbone.unet.eval()

    selected_set = set(selected_keys)
    max_frozen_abs = 0.0
    n_changed = 0
    with torch.no_grad():
        for full_k, param in backbone._all_param_map().items():
            cur = param.detach().cpu()
            diff = float((cur.double() - before_all[full_k].double()).abs().max().item()) if cur.numel() > 0 else 0.0
            if full_k in selected_set:
                if diff > 0.0:
                    n_changed += 1
            else:
                max_frozen_abs = max(max_frozen_abs, diff)
    if max_frozen_abs > 0.0:
        raise RuntimeError(f"frozen parameters modified during AdvUnlearn: max_abs={max_frozen_abs:.3e}")

    return {
        "edited": selected_keys,
        "metrics": {
            "n_tensors": len(selected_keys),
            "n_changed": n_changed,
            "max_frozen_abs_diff": max_frozen_abs,
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "unlearn_loss_final": unlearn_losses[-1],
            "retain_loss_final": retain_losses[-1],
        },
    }
