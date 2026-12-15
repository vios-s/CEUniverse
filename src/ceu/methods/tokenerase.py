# MIT License — Copyright (c) 2026 CEUniverse authors
"""TokenErase (Learned Eraser Token + Multi-Reference Self-Attention Injection).

Clean-room reimplementation of TokenErase (CVPR 2026 Findings,
``github.com/xszz666/TokenErase``) optimizing an in-memory slider-scaled eraser
token embedding with Multi-Reference Self-Attention (MRSA using ``einops``) and
optional COCO retain invariance, exporting a reversible ``hook_config`` artifact
with zero mutation to frozen UNet or base text-encoder weights.
"""
from __future__ import annotations

import logging
import math
import random
import time
from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from pydantic import BaseModel, ConfigDict, Field

from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.spec import RunSpec

class _TokenEraseHookHandle:
    """Logical handle wrapping both pre-hook and embedding-hook for clean removal."""

    def __init__(self, handles: list[Any]) -> None:
        self._handles = handles

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def install_tokenerase_hook(
    backbone: Any, learned_vec: torch.Tensor, inference_scale: float
) -> _TokenEraseHookHandle:
    """Attach reversible input-embedding EOT injection hook matching ``_encode_with_eraser``."""
    state: dict[str, Any] = {"input_ids": None}
    vec = learned_vec.detach().clone()
    eos_token_id = getattr(getattr(backbone, "tokenizer", None), "eos_token_id", None)

    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        state["input_ids"] = args[0] if len(args) > 0 else kwargs.get("input_ids")

    def _emb_hook(_emb_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        input_ids = state.get("input_ids")
        state["input_ids"] = None
        if input_ids is None or output.ndim != 3 or output.shape[1] <= 1:
            return output
        steered = output.clone()
        delta_vec = (vec.to(device=steered.device, dtype=steered.dtype) * float(inference_scale)).squeeze(0).squeeze(0)
        bsz, seq_len, _ = steered.shape
        for b in range(min(bsz, int(input_ids.shape[0]))):
            row = input_ids[b]
            if eos_token_id is not None:
                matches = (row == int(eos_token_id)).nonzero(as_tuple=False)
                pos = int(matches[0].item()) if matches.numel() > 0 else seq_len - 1
                # Skip empty/unconditional prompt ("") whose first EOS sits at index <= 1
                if pos <= 1:
                    continue
            else:
                pos = seq_len - 1
            steered[b, pos, :] = delta_vec
        return steered

    emb_mod = backbone.text_encoder.get_input_embeddings()
    pre_h = backbone.text_encoder.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    emb_h = emb_mod.register_forward_hook(_emb_hook)
    wrapper = _TokenEraseHookHandle([pre_h, emb_h])
    hooks = getattr(backbone.text_encoder, "_ceu_tokenerase_hooks", None)
    if hooks is None:
        hooks = []
        setattr(backbone.text_encoder, "_ceu_tokenerase_hooks", hooks)
    hooks.append(wrapper)
    return wrapper


def _make_tokenerase_runtime_hook(learned_vec: torch.Tensor, inference_scale: float):
    """Legacy hidden-state fallback kept for backward compatibility; prefer ``install_tokenerase_hook``."""

    def _runtime_hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        hs = output[0] if isinstance(output, (tuple, dict)) or hasattr(output, "last_hidden_state") else output
        vec = learned_vec.to(device=hs.device, dtype=hs.dtype) * float(inference_scale)
        steered = hs.clone()
        if steered.ndim == 3 and steered.shape[1] > 1:
            steered[:, -1:, :] = steered[:, -1:, :] + vec
        if isinstance(output, tuple):
            return (steered, *output[1:])
        if hasattr(output, "last_hidden_state") and isinstance(output, dict):
            od = dict(output)
            od["last_hidden_state"] = steered
            return type(output)(**od)
        return steered

    return _runtime_hook


CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Hyperparameters matching TokenErase (CVPR 2026 Findings)."""

    model_config = ConfigDict(extra="forbid")

    iterations: int = Field(default=200, ge=1)
    lr: float = Field(default=1e-2, gt=0.0)
    slider_scales: list[float] = Field(default_factory=lambda: [0.0, 1.0, 2.0])
    default_inference_scale: float = 1.5
    reg_weight: float = Field(default=1.0, ge=0.0)
    ddim_steps: int = Field(default=50, ge=2)
    enable_mrsa: bool = True
    style_fidelity: float = Field(default=0.1, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, ge=0.0)


def mrsa_attention_mix(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    *,
    style_fidelity: float = 0.1,
    ref_weight: float = 1.0,
) -> torch.Tensor:
    """Multi-Reference Self-Attention mixing batch target [0] with reference [1:] via ``einops``."""
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    qh = rearrange(q, "(b h) n d -> h (b n) d", h=num_heads)
    kh = rearrange(k, "(b h) n d -> h (b n) d", h=num_heads)
    vh = rearrange(v, "(b h) n d -> h (b n) d", h=num_heads)

    b_total = q.shape[0] // num_heads
    if b_total <= 1:
        sim = torch.einsum("h i d, h j d -> h i j", qh, kh) * scale
        out_m = torch.einsum("h i j, h j d -> h i d", sim.softmax(dim=-1), vh)
        return rearrange(out_m, "h (b n) d -> b n (h d)", b=b_total)

    n_tok = q.shape[1]
    q0 = qh[:, :n_tok, :]
    # Combine self-keys + weighted reference keys across reference items
    k_ref = kh[:, n_tok:, :]
    sim_self = torch.einsum("h i d, h j d -> h i j", q0, kh[:, :n_tok, :]) * scale
    sim_ref = torch.einsum("h i d, h j d -> h i j", q0, k_ref) * scale + math.log(
        max(ref_weight, 1e-6)
    )
    probs = torch.cat([sim_self, sim_ref], dim=-1).softmax(dim=-1)
    out_mrsa = torch.einsum("h i j, h j d -> h i d", probs, vh)
    out_orig = torch.einsum("h i j, h j d -> h i d", sim_self.softmax(dim=-1), vh[:, :n_tok, :])
    mixed0 = (1.0 - float(style_fidelity)) * out_mrsa + float(style_fidelity) * out_orig

    # Rest of batch runs standard self-attention
    sim_rest = torch.einsum("h i d, h j d -> h i j", qh[:, n_tok:, :], k_ref) * scale
    out_rest = torch.einsum("h i j, h j d -> h i d", sim_rest.softmax(dim=-1), vh[:, n_tok:, :])
    cat = torch.cat([mixed0, out_rest], dim=1)
    return rearrange(cat, "h (b n) d -> b n (h d)", b=b_total)


class _MRSASelfAttnProcessor:
    """Self-attention processor invoking MRSA over UNet ``attn1`` during training."""

    def __init__(self, *, style_fidelity: float = 0.1) -> None:
        self.style_fidelity = float(style_fidelity)
        self.enabled = False

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            bs, ch, h, w = hidden_states.shape
            hidden_states = hidden_states.view(bs, ch, h * w).transpose(1, 2)
        else:
            bs = hidden_states.shape[0]
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        q = attn.head_to_batch_dim(attn.to_q(hidden_states))
        k = attn.head_to_batch_dim(attn.to_k(hidden_states))
        v = attn.head_to_batch_dim(attn.to_v(hidden_states))

        if self.enabled and bs > 1:
            out = mrsa_attention_mix(q, k, v, attn.heads, style_fidelity=self.style_fidelity)
        else:
            probs = attn.get_attention_scores(q, k, attention_mask)
            out = attn.batch_to_head_dim(torch.bmm(probs, v))

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(bs, ch, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


@contextmanager
def _mrsa_attn1_context(unet: nn.Module, style_fidelity: float) -> Iterator[list[_MRSASelfAttnProcessor]]:
    orig_procs = dict(unet.attn_processors)
    procs: list[_MRSASelfAttnProcessor] = []
    new_procs = dict(orig_procs)
    for k in orig_procs:
        if "attn1" in k:
            p = _MRSASelfAttnProcessor(style_fidelity=style_fidelity)
            new_procs[k] = p
            procs.append(p)
    unet.set_attn_processor(new_procs)
    try:
        yield procs
    finally:
        unet.set_attn_processor(orig_procs)


def compute_tokenerase_loss(
    target_pred: torch.Tensor,
    positive_pred: torch.Tensor,
    neutral_pred: torch.Tensor,
    *,
    scale: float,
    coco_learned: torch.Tensor | None = None,
    coco_orig: torch.Tensor | None = None,
    reg_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(total, main_loss, reg_loss)`` matching TokenErase slider objective."""
    guided = neutral_pred.float() - float(scale) * (positive_pred.float() - neutral_pred.float())
    main_loss = F.mse_loss(target_pred.float(), guided.detach())
    if coco_learned is not None and coco_orig is not None and reg_weight > 0.0:
        reg_loss = F.mse_loss(coco_learned.float(), coco_orig.float().detach())
    else:
        reg_loss = torch.zeros_like(main_loss)
    return main_loss + float(reg_weight) * reg_loss, main_loss, reg_loss


def remove_tokenerase_hooks(backbone: Any) -> int:
    """Remove reversible TokenErase conditioning hooks from ``backbone.text_encoder``."""
    hooks = getattr(backbone.text_encoder, "_ceu_tokenerase_hooks", None)
    if not hooks:
        return 0
    cnt = 0
    for h in list(hooks):
        h.remove()
        cnt += 1
    hooks.clear()
    return cnt


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Optimize slider eraser token vector & attach reversible runtime hook (zero weight edits)."""
    if not spec.erase:
        raise ValueError("TokenErase requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    all_before = {k: p.detach().cpu().clone() for k, p in backbone._all_param_map().items()}
    backbone.unet.eval()
    backbone.text_encoder.eval()
    backbone.unet.requires_grad_(False)
    for mod in backbone.text_encoders():
        mod.requires_grad_(False)
    remove_tokenerase_hooks(backbone)

    anchor_prompts = (
        [spec.anchor.strip()]
        if isinstance(spec.anchor, str) and spec.anchor.strip()
        else ["a neutral scene"]
    )
    preserve_prompts = list(spec.preserve) if spec.preserve else ["a photo of an object"]

    # Initialize learnable in-memory eraser token from anchor token embedding
    with torch.no_grad():
        init_emb, _ids, _mask = backbone.token_embeddings([anchor_prompts[0]])
        d_tok = int(init_emb.shape[-1])
        eraser_vec = nn.Parameter(
            init_emb[:, 1:2, :].detach().clone().to(device=backbone.device, dtype=torch.float32)
        )
        base_prompt_data: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for txt in list(dict.fromkeys([""] + list(spec.erase) + anchor_prompts + preserve_prompts)):
            te, ti, tm = backbone.token_embeddings([txt])
            base_prompt_data[txt] = (
                te.detach().to(device=backbone.device, dtype=torch.float32),
                ti.detach().to(device=backbone.device),
                tm.detach().to(device=backbone.device),
            )
        emb_0 = backbone.encode([""], grad=False).tokens.detach().to(backbone.device, torch.float32)

    scheduler = make_esd_ddim_scheduler(
        backbone.scheduler.config, sampling_steps=hp.ddim_steps, device=backbone.device
    )
    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
    optimizer = torch.optim.AdamW([eraser_vec], lr=hp.lr)

    rng = random.Random(spec.seed)
    gen = torch.Generator("cpu").manual_seed(spec.seed)
    in_ch = int(backbone.unet.config.in_channels)
    hw = int(backbone.unet.config.sample_size)
    losses: list[float] = []

    def _encode_with_eraser(prompt: str, sc: float) -> torch.Tensor:
        base_e, ids, mask = base_prompt_data[prompt]
        pos = max(1, min(int(mask[0].sum().item()) - 1, base_e.shape[1] - 1))
        patched = base_e.clone()
        patched[:, pos : pos + 1, :] = float(sc) * eraser_vec
        return backbone.encode_from_embeddings(patched, ids, mask).tokens

    with _mrsa_attn1_context(backbone.unet, hp.style_fidelity) as mrsa_procs:
        for _step in range(hp.iterations):
            e_txt = rng.choice(list(spec.erase))
            a_txt = rng.choice(anchor_prompts)
            p_txt = rng.choice(preserve_prompts)
            sc = float(rng.choice(hp.slider_scales))
            t_idx = rng.randrange(1, max(2, hp.ddim_steps - 1))

            with torch.no_grad():
                for p in mrsa_procs:
                    p.enabled = False
                z_T = torch.randn((1, in_ch, hw, hw), generator=gen, dtype=torch.float32).to(backbone.device)
                z_T = z_T * float(scheduler.init_noise_sigma)
                scheduler.set_timesteps(hp.ddim_steps, device=backbone.device)
                cur = z_T
                pos_emb_st = backbone.encode([e_txt], grad=False).tokens.detach().to(backbone.device, torch.float32)
                for ts in scheduler.timesteps[:t_idx]:
                    lat_in = scheduler.scale_model_input(cur.repeat(2, 1, 1, 1), ts)
                    nu, nc = backbone.unet(
                        lat_in, ts, encoder_hidden_states=torch.cat([emb_0, pos_emb_st], dim=0)
                    ).sample.chunk(2)
                    cur = scheduler.step(nu + 3.0 * (nc - nu), ts, cur, eta=0.0).prev_sample
                ts_train = torch.tensor(
                    min(num_train_t - 1, int(round(t_idx * num_train_t / hp.ddim_steps))),
                    device=backbone.device,
                    dtype=torch.long,
                )

                pos_pred = backbone.unet(cur, ts_train, encoder_hidden_states=pos_emb_st).sample
                neu_pred = backbone.unet(
                    cur, ts_train, encoder_hidden_states=backbone.encode([a_txt], grad=False).tokens.detach()
                ).sample
                coco_tok = backbone.encode([p_txt], grad=False).tokens.detach().to(backbone.device, torch.float32)
                coco_orig = backbone.unet(cur, ts_train, encoder_hidden_states=coco_tok).sample

            optimizer.zero_grad(set_to_none=True)
            for p in mrsa_procs:
                p.enabled = bool(hp.enable_mrsa)
            target_cond = _encode_with_eraser(e_txt, sc)
            if hp.enable_mrsa:
                ref_cond = backbone.encode([a_txt], grad=False).tokens.detach().to(backbone.device, torch.float32)
                pred_cat = backbone.unet(
                    cur.repeat(2, 1, 1, 1),
                    ts_train.repeat(2),
                    encoder_hidden_states=torch.cat([target_cond, ref_cond], dim=0),
                ).sample
                target_pred = pred_cat[:1]
            else:
                target_pred = backbone.unet(cur, ts_train, encoder_hidden_states=target_cond).sample

            for p in mrsa_procs:
                p.enabled = False
            coco_cond = _encode_with_eraser(p_txt, sc)
            coco_pred = backbone.unet(cur, ts_train, encoder_hidden_states=coco_cond).sample

            loss, _lm, _lr = compute_tokenerase_loss(
                target_pred,
                pos_pred,
                neu_pred,
                scale=sc,
                coco_learned=coco_pred,
                coco_orig=coco_orig,
                reg_weight=hp.reg_weight,
            )
            loss.backward()
            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_([eraser_vec], hp.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().item()))

    # Attach reversible runtime input-embedding EOT injection hook matching _encode_with_eraser
    learned_vec = eraser_vec.detach().clone()
    install_tokenerase_hook(backbone, learned_vec, float(hp.default_inference_scale))

    max_diff = max(
        (float((p.detach().cpu() - all_before[k]).abs().max().item()) for k, p in backbone._all_param_map().items()),
        default=0.0,
    )
    wall_s = time.perf_counter() - t0
    logger.info("TokenErase ready | loss %.6f -> %.6f | max_diff=%.1e", losses[0], losses[-1], max_diff)
    return {
        "edited": [],
        "hook_config": {
            "method": "tokenerase",
            "concepts": list(spec.erase),
            "default_inference_scale": float(hp.default_inference_scale),
            "token_dim": d_tok,
            "layers": ["text_encoder"],
        },
        "hook_tensors": {
            "eraser_token_embed": learned_vec.cpu(),
        },
        "metrics": {
            "n_hook_layers": 1,
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "max_frozen_abs_diff": max_diff,
            "wall_s": wall_s,
        },
    }
