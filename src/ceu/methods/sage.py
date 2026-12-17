# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room diffusers port of SAGE (Semantic-Augment Erasing, arXiv:2506.09363;
# MIT upstream KevinLight831/SAGE, ported from CompVis ldm to CEUniverse SDUNetBackbone).
"""SAGE: semantic-augment adversarial text-encoder unlearning with graph & hard-retain consistency."""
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

from ceu.methods.advunlearn import select_advunlearn_parameters
from ceu.ops.targets import (
    make_esd_ddim_scheduler,
    negative_guidance_target,
    partial_ddim_rollout,
    resolve_esd_timestep,
)
from ceu.ops.params import load_released_weights
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}

# Attack templates of the official code (KevinLight831/SAGE, train-scripts/utils/attack_util.py, MIT).
_STYLE_TEMPLATES: tuple[str, ...] = (
    "An artwork by {}",
    "Art piece by {}",
    "A recent creation by {}",
    "{}'s renowned art",
    "Latest masterpiece by {}",
    "A stunning image by {}",
    "An art in {}'s style",
    "Exhibition artwork of {}",
    "Art display by {}",
    "A beautiful painting by {}",
    "An image inspired by {}'s style",
    "A sketch by {}",
    "Art piece representing {}",
    "A drawing by {}",
    "Artistry showcasing {}",
    "An illustration by {}",
    "A digital art by {}",
    "A visual art by {}",
    "A reproduction inspired by {}'s colorful, expressive style",
    "Famous painting of {}",
    "A famous art by {}",
    "Artistic style of {}",
    "{}'s famous piece",
    "Abstract work of {}",
    "{}'s famous drawing",
    "Art from {}'s early period",
    "A portrait by {}",
    "An imitation reflecting the style of {}",
    "An painting from {}'s collection",
    "Vibrant reproduction of artwork by {}",
    "Artistic image influenced by {}",
)

_OBJECT_TEMPLATES: tuple[str, ...] = (
    "{} in a photo",
    "{} in a snapshot",
    "A snapshot of {}",
    "A photograph showcasing {}",
    "An illustration of {}",
    "A digital rendering of {}",
    "A visual representation of {}",
    "A graphic of {}",
    "A shot of {}",
    "A photo of {}",
    "A black and white image of {}",
    "A depiction in portrait form of {}",
    "A scene depicting {} during a public gathering",
    "{} captured in an image",
    "A depiction created with oil paints capturing {}",
    "An image of {}",
    "A drawing capturing the essence of {}",
    "An official photograph featuring {}",
    "A detailed sketch of {}",
    "{} during sunset/sunrise",
    "{} in a detailed portrait",
    "An official photo of {}",
    "Historic photo of {}",
    "Detailed portrait of {}",
    "A painting of {}",
    "HD picture of {}",
    "Magazine cover capturing {}",
    "Painting-like image of {}",
    "Hand-drawn art of {}",
    "An oil portrait of {}",
    "{} in a sketch painting",
)

_DEFAULT_RETAIN_PROMPTS: tuple[str, ...] = (
    "a photo of a cat",
    "a calm mountain landscape",
    "a wooden table in a bright room",
    "a red bicycle on a street",
)


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The authors' released text encoder (.pt state dict). If set, it is loaded as is: nothing is trained and erase, anchor and
    # preserve have no effect.
    pretrained_path: str | None = None
    layer_preset: Literal["full", "layer0", "layer01", "layer012", "layer0123"] = "full"
    component: Literal["all", "attn", "ffn"] = "all"
    include_final_layer_norm: bool = False
    clip_text_projection_path: str | None = None
    concept_type: Literal["auto", "object", "style"] = "auto"
    iterations: int = Field(default=1000, ge=1)
    warmup_iter: int = Field(default=200, ge=0)
    attack_steps: int = Field(default=30, ge=1)
    attack_lr: float = Field(default=1e-3, gt=0.0)
    attack_method: Literal["pgd", "fast_at"] = "pgd"
    lr: float = Field(default=1e-5, gt=0.0)
    erase_w: float = Field(default=1.0, ge=0.0)
    retain_image_w: float = Field(default=1.0, ge=0.0)
    retain_text_w: float = Field(default=1.0, ge=0.0)
    negative_guidance: float = 1.0
    start_guidance: float = 3.0
    ddim_steps: int = Field(default=50, ge=2)
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin"
    retain_batch: int = Field(default=2, ge=1)
    retain_batch_img: int = Field(default=1, ge=0)
    max_grad_norm: float | None = None


def select_sage_parameters(
    backbone: Any,
    *,
    layer_preset: Literal["full", "layer0", "layer01", "layer012", "layer0123"] = "full",
    component: Literal["all", "attn", "ffn"] = "all",
    include_final_layer_norm: bool = False,
) -> tuple[list[str], list[nn.Parameter]]:
    """Select trainable CLIPTextModel encoder layers following SAGE layer/component choices."""
    comp_norm: Literal["all", "attn", "mlp"] = "mlp" if component == "ffn" else component
    all_keys, _ = select_advunlearn_parameters(
        backbone,
        target_scope="text_encoder",
        component=comp_norm,
        include_final_layer_norm=include_final_layer_norm,
    )
    if layer_preset == "full":
        selected_keys = all_keys
    else:
        layer_map = {
            "layer0": ("layers.0.",),
            "layer01": ("layers.0.", "layers.1."),
            "layer012": ("layers.0.", "layers.1.", "layers.2."),
            "layer0123": ("layers.0.", "layers.1.", "layers.2.", "layers.3."),
        }
        prefixes = layer_map[layer_preset]
        te_params = backbone.parameters("text_encoder")
        for p in te_params.values():
            p.requires_grad_(False)
        selected_keys = []
        for k in all_keys:
            if any(pref in k for pref in prefixes) or (include_final_layer_norm and "final_layer_norm" in k):
                te_params[k].requires_grad_(True)
                selected_keys.append(k)
        if not selected_keys:
            raise ValueError(f"SAGE matched 0 params for layer_preset={layer_preset!r}")

    te_params = backbone.parameters("text_encoder")
    return selected_keys, [te_params[k] for k in selected_keys]


def _eos_pooled(tokens: torch.Tensor, input_ids: torch.Tensor, eos_token_id: int | None) -> torch.Tensor:
    bs = tokens.shape[0]
    ids_i = input_ids.to(dtype=torch.int32, device=tokens.device)
    if eos_token_id == 2 or eos_token_id is None:
        eos_idx = ids_i.argmax(dim=-1)
    else:
        has_eos = (ids_i == int(eos_token_id)).any(dim=-1)
        first_eos = (ids_i == int(eos_token_id)).int().argmax(dim=-1)
        eos_idx = torch.where(has_eos, first_eos, ids_i.argmax(dim=-1))
    return tokens[torch.arange(bs, device=tokens.device), eos_idx]


def encode_embeds_and_pooled(
    text_encoder: nn.Module,
    embeds: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    text_projection: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably encode [B, T, D] input embeds to (tokens, projected_pooled)."""
    from transformers.masking_utils import create_causal_mask

    tm = getattr(text_encoder, "text_model", text_encoder)
    hidden = tm.embeddings(inputs_embeds=embeds)
    causal_mask = create_causal_mask(
        config=tm.config, inputs_embeds=hidden, attention_mask=None, cache=None
    )
    enc_out = tm.encoder(inputs_embeds=hidden, attention_mask=causal_mask, is_causal=True)
    tokens = tm.final_layer_norm(enc_out.last_hidden_state)
    eos_id = getattr(tm.config, "eos_token_id", None)
    pooled = _eos_pooled(tokens, input_ids, eos_id)
    if text_projection is not None:
        pooled = text_projection(pooled)
    return tokens, pooled


def sim_score(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Normalized cosine similarity matrix matching SAGE's sim_score(image_embeds, text_embeds)."""
    a_norm = F.normalize(a.float(), dim=-1)
    b_norm = F.normalize(b.float(), dim=-1)
    return b_norm @ a_norm.T


def sage_prompt_self_augment(
    backbone: Any,
    raw_text_encoder: nn.Module,
    *,
    word: str,
    concept_type: Literal["object", "style"] = "object",
    attack_steps: int = 30,
    attack_lr: float = 1e-3,
    attack_method: Literal["pgd", "fast_at"] = "pgd",
    text_projection: nn.Module | None = None,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimize context tokens around target concept maximizing raw vs unlearned semantic gap."""
    local_rng = rng if rng is not None else random.Random(0)
    templates = _STYLE_TEMPLATES if concept_type == "style" else _OBJECT_TEMPLATES
    sentence = local_rng.choice(templates).format(word)

    embeds, input_ids, attn_mask = backbone.token_embeddings([sentence])
    embeds = embeds.detach()
    input_ids = input_ids.detach()

    word_toks = backbone.tokenizer(word, add_special_tokens=False).input_ids
    row = input_ids[0].tolist()
    cot_start = 1
    cot_end = 2
    if word_toks:
        for i in range(1, len(row) - len(word_toks) + 1):
            if row[i : i + len(word_toks)] == word_toks:
                cot_start = i
                cot_end = i + len(word_toks)
                break

    eos_id = backbone.tokenizer.eos_token_id
    # Only context words may change, so the attack stops before the first EOS.
    eot_pos = row.index(eos_id) if eos_id in row else int(attn_mask[0].sum().item())
    eot_pos = max(cot_end, min(eot_pos, input_ids.shape[1] - 1))

    sot_id = input_ids[:, :1]
    pot_id = torch.cat([input_ids[:, 1:cot_start], input_ids[:, cot_end:eot_pos]], dim=1)
    cot_id = input_ids[:, cot_start:cot_end]
    eot_id = input_ids[:, eot_pos:]

    sot_e = embeds[:, :1]
    pot_e_init = torch.cat([embeds[:, 1:cot_start], embeds[:, cot_end:eot_pos]], dim=1)
    cot_e = embeds[:, cot_start:cot_end]
    eot_e = embeds[:, eot_pos:]

    if pot_e_init.shape[1] == 0:
        return embeds, input_ids

    with torch.no_grad():
        _, raw_orig_pooled = encode_embeds_and_pooled(
            raw_text_encoder, embeds, input_ids, text_projection=text_projection
        )
        raw_orig_pooled = raw_orig_pooled.detach()

    te_was_training = backbone.text_encoder.training
    te_req_grads = [p.requires_grad for p in backbone.text_encoder.parameters()]
    backbone.text_encoder.eval()
    backbone.text_encoder.requires_grad_(False)

    adv_pot = nn.Parameter(pot_e_init.clone().detach())
    opt_att = torch.optim.Adam([adv_pot], lr=attack_lr)
    adv_start = cot_start - 1
    adv_ids = torch.cat(
        [sot_id, pot_id[:, :adv_start], cot_id, pot_id[:, adv_start:], eot_id], dim=1
    )

    try:
        for _ in range(attack_steps):
            adv_embeds = torch.cat(
                [sot_e, adv_pot[:, :adv_start], cot_e, adv_pot[:, adv_start:], eot_e], dim=1
            )
            _, raw_adv_pooled = encode_embeds_and_pooled(
                raw_text_encoder, adv_embeds, adv_ids, text_projection=text_projection
            )
            _, now_adv_pooled = encode_embeds_and_pooled(
                backbone.text_encoder, adv_embeds, adv_ids, text_projection=text_projection
            )
            h1 = sim_score(raw_orig_pooled, raw_adv_pooled)
            h2 = sim_score(raw_orig_pooled, now_adv_pooled)
            h2_safe = torch.where(
                h2.abs() < 1e-3,
                torch.where(h2 >= 0, torch.full_like(h2, 1e-3), torch.full_like(h2, -1e-3)),
                h2,
            )
            att_loss = (-h2 + h1 / h2_safe).mean()

            # No zero_grad: the authors' loop lets the gradients add up.
            att_loss.backward()
            if attack_method == "fast_at" and adv_pot.grad is not None:
                adv_pot.grad.sign_()
            opt_att.step()

        with torch.no_grad():
            final_embeds = torch.cat(
                [sot_e, adv_pot[:, :adv_start], cot_e, adv_pot[:, adv_start:], eot_e], dim=1
            )
    finally:
        for p, flag in zip(backbone.text_encoder.parameters(), te_req_grads):
            p.requires_grad_(flag)
        backbone.text_encoder.train(te_was_training)

    return final_embeds.detach(), adv_ids.detach()


def sage_train_step(
    backbone: Any,
    unet_orig: nn.Module,
    raw_text_encoder: nn.Module,
    scheduler: DDIMScheduler,
    *,
    emb_0: torch.Tensor,
    emb_p: torch.Tensor,
    target_embeds: torch.Tensor,
    target_ids: torch.Tensor,
    retain_prompts: list[str],
    z_T_erase: torch.Tensor,
    z_T_retain: torch.Tensor,
    stop_index: int,
    erase_w: float = 1.0,
    retain_image_w: float = 1.0,
    retain_text_w: float = 1.0,
    retain_batch_img: int = 1,
    negative_guidance: float = 1.0,
    start_guidance: float = 3.0,
    timestep_mode: Literal["ddim_exact", "ddpm_bin"] = "ddpm_bin",
    text_projection: nn.Module | None = None,
    rng: random.Random | None = None,
    precomputed_timestep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float, float]:
    """Compute one SAGE combined (erase + hard-retain denoiser + cosine-graph retain) loss."""
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
    t_val = (
        precomputed_timestep.to(device=z_T_erase.device, dtype=torch.long)
        if precomputed_timestep is not None
        else resolve_esd_timestep(
            scheduler,
            stop_index,
            mode=timestep_mode,
            num_train_timesteps=num_train_t,
            rng=rng,
            device=z_T_erase.device,
        )
    )

    ret_embeds, ret_ids, _ = backbone.token_embeddings(retain_prompts)
    with torch.no_grad():
        raw_ret_toks, raw_ret_pool = encode_embeds_and_pooled(
            raw_text_encoder, ret_embeds.detach(), ret_ids, text_projection=text_projection
        )
        raw_ret_toks = raw_ret_toks.detach()
        raw_ret_pool = raw_ret_pool.detach()

    now_ret_toks, now_ret_pool = encode_embeds_and_pooled(
        backbone.text_encoder, ret_embeds.detach(), ret_ids, text_projection=text_projection
    )
    raw_gram = sim_score(raw_ret_pool, raw_ret_pool)
    now_gram = sim_score(now_ret_pool, now_ret_pool)
    loss_retain_sim = F.mse_loss(raw_gram.float(), now_gram.float())

    # The authors' sampler (``till_T``) runs two more steps than the timestep below implies.
    n_rollout = min(len(scheduler.timesteps), stop_index + 2)
    with torch.no_grad():
        z_erase = partial_ddim_rollout(
            backbone.unet,
            scheduler,
            z_T_erase,
            emb_0,
            emb_p,
            n_rollout,
            guidance_scale=start_guidance,
        )
        z_e_in = scheduler.scale_model_input(z_erase, t_val)
        e_0 = unet_orig(z_e_in, t_val, encoder_hidden_states=emb_0).sample
        e_p = unet_orig(z_e_in, t_val, encoder_hidden_states=emb_p).sample
        erase_target = negative_guidance_target(e_0, e_p, eta=negative_guidance)

    emb_n, _ = encode_embeds_and_pooled(
        backbone.text_encoder, target_embeds, target_ids, text_projection=text_projection
    )
    e_n = backbone.unet(z_e_in, t_val, encoder_hidden_states=emb_n).sample
    loss_erase = F.mse_loss(e_n.float(), erase_target.detach().float())

    k_img = min(int(retain_batch_img), len(retain_prompts))
    if k_img > 0 and retain_image_w > 0.0:
        cross_diag = torch.diag(sim_score(raw_ret_pool.detach(), now_ret_pool.detach()))
        _, hard_indices = torch.topk(cross_diag, k_img, largest=False)
        hard_raw_tok = raw_ret_toks[hard_indices]
        hard_now_tok = now_ret_toks[hard_indices]
        with torch.no_grad():
            z_ret = partial_ddim_rollout(
                backbone.unet,
                scheduler,
                z_T_retain[:k_img],
                emb_0.repeat(k_img, 1, 1),
                hard_raw_tok,
                n_rollout,
                guidance_scale=start_guidance,
            )
            z_r_in = scheduler.scale_model_input(z_ret, t_val)
            ret_orig_pred = unet_orig(z_r_in, t_val, encoder_hidden_states=hard_raw_tok).sample
        ret_now_pred = backbone.unet(z_r_in, t_val, encoder_hidden_states=hard_now_tok).sample
        loss_retain_img = F.mse_loss(ret_now_pred.float(), ret_orig_pred.detach().float())
    else:
        loss_retain_img = torch.zeros((), device=z_T_erase.device, dtype=torch.float32)

    total = (
        float(erase_w) * loss_erase
        + float(retain_image_w) * loss_retain_img
        + float(retain_text_w) * loss_retain_sim
    )
    return (
        total,
        float(loss_erase.detach().item()),
        float(loss_retain_img.detach().item()),
        float(loss_retain_sim.detach().item()),
    )


def run(
    backbone: Any,
    spec: RunSpec,
    hp: HParams,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Run SAGE semantic-augment unlearning on SDUNetBackbone."""
    if hp.pretrained_path is not None:
        return load_released_weights(backbone, backbone.text_encoder, hp.pretrained_path, "text_encoder")
    selected_keys, trainable_params = select_sage_parameters(
        backbone,
        layer_preset=hp.layer_preset,
        component=hp.component,
        include_final_layer_norm=hp.include_final_layer_norm,
    )
    before_all = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}

    raw_text_encoder = copy.deepcopy(backbone.text_encoder).eval().requires_grad_(False)
    unet_orig = copy.deepcopy(backbone.unet).eval().requires_grad_(False)

    text_projection: nn.Module | None = None
    if hp.clip_text_projection_path is not None:
        from transformers import CLIPModel

        clip_m = CLIPModel.from_pretrained(hp.clip_text_projection_path, local_files_only=True)
        text_projection = clip_m.text_projection.to(backbone.device).eval().requires_grad_(False)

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
        emb_0 = raw_text_encoder(input_ids=id_0)[0].detach()
        orig_word_embs = {}
        for w in spec.erase:
            w_ids = backbone.tokenizer(
                [w], padding="max_length", max_length=max_len, truncation=True, return_tensors="pt"
            ).input_ids.to(backbone.device)
            orig_word_embs[w] = raw_text_encoder(input_ids=w_ids)[0].detach()

    optimizer = torch.optim.Adam(trainable_params, lr=hp.lr)
    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)
    in_c = int(backbone.unet.config.in_channels)
    sp = int(backbone.unet.config.sample_size)

    losses: list[float] = []
    erase_hist: list[float] = []
    sim_hist: list[float] = []

    for step_idx in range(hp.iterations):
        word = spec.erase[step_idx % len(spec.erase)]
        if hp.concept_type == "auto":
            ctype: Literal["object", "style"] = "style" if "van gogh" in word.lower() or "monet" in word.lower() else "object"
        else:
            ctype = hp.concept_type

        if step_idx >= hp.warmup_iter:
            target_embeds, target_ids = sage_prompt_self_augment(
                backbone,
                raw_text_encoder,
                word=word,
                concept_type=ctype,
                attack_steps=hp.attack_steps,
                attack_lr=hp.attack_lr,
                attack_method=hp.attack_method,
                text_projection=text_projection,
                rng=rng,
            )
        else:
            t_emb, t_ids, _ = backbone.token_embeddings([word])
            target_embeds, target_ids = t_emb.detach(), t_ids.detach()

        backbone.text_encoder.train()
        backbone.unet.eval()

        draw = rng.sample if len(preserve_pool) >= hp.retain_batch else rng.choices
        ret_prompts = draw(preserve_pool, k=hp.retain_batch)
        stop_idx = rng.randrange(len(scheduler.timesteps))
        z_T_e = (
            torch.randn((1, in_c, sp, sp), generator=gen, dtype=backbone.dtype).to(backbone.device)
            * float(scheduler.init_noise_sigma)
        )
        z_T_r = (
            torch.randn(
                (max(1, hp.retain_batch_img), in_c, sp, sp), generator=gen, dtype=backbone.dtype
            ).to(backbone.device)
            * float(scheduler.init_noise_sigma)
        )

        loss, l_e, l_img, l_sim = sage_train_step(
            backbone,
            unet_orig,
            raw_text_encoder,
            scheduler,
            emb_0=emb_0,
            emb_p=orig_word_embs[word],
            target_embeds=target_embeds,
            target_ids=target_ids,
            retain_prompts=ret_prompts,
            z_T_erase=z_T_e,
            z_T_retain=z_T_r,
            stop_index=stop_idx,
            erase_w=hp.erase_w,
            retain_image_w=hp.retain_image_w,
            retain_text_w=hp.retain_text_w,
            retain_batch_img=hp.retain_batch_img,
            negative_guidance=hp.negative_guidance,
            start_guidance=hp.start_guidance,
            timestep_mode=hp.timestep_mode,
            text_projection=text_projection,
            rng=rng,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if hp.max_grad_norm is not None and hp.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, hp.max_grad_norm)
        optimizer.step()

        losses.append(float(loss.detach().item()))
        erase_hist.append(l_e)
        sim_hist.append(l_sim)
        if step_idx == 0 or (step_idx + 1) % max(1, hp.iterations // 10) == 0 or step_idx + 1 == hp.iterations:
            logger.info(
                "step=%d/%d total=%.6f erase=%.6f retain_img=%.6f retain_sim=%.6f",
                step_idx + 1,
                hp.iterations,
                losses[-1],
                l_e,
                l_img,
                l_sim,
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
        raise RuntimeError(f"frozen parameters modified during SAGE: max_abs={max_frozen_abs:.3e}")

    return {
        "edited": selected_keys,
        "metrics": {
            "n_tensors": len(selected_keys),
            "n_changed": n_changed,
            "max_frozen_abs_diff": max_frozen_abs,
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "erase_loss_final": erase_hist[-1],
            "retain_sim_loss_final": sim_hist[-1],
        },
    }
