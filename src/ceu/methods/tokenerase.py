# MIT License — Copyright (c) 2026 CEUniverse authors
"""TokenErase: one learned text token, appended to every prompt, that suppresses a concept.

Ported from github.com/xszz666/TokenErase @53ad396 (Zou et al., CVPR 2026 Findings): the training loop of ``train.py``,
``textsliders/{train_util,prompt_util}.py`` and ``ref_util/{mrsa_integrated,hack_attention_integrated}.py``.
Upstream states no licence; permission from the authors is pending.

The prompt becomes ``"<prompt>, <token>"``. Only the token's input embedding is trained; its strength is a factor on the
text-encoder OUTPUT at the token's position. After ``text_train_steps`` text-only steps, reference images of the concept
are injected into the last six self-attention layers.

Upstream's injection never runs: the step counter of ``MultiReferenceSelfAttention`` is not reset, passes ``end_step``
(50) within the first few text-only steps, and then disables it. The default here is what the released code computes:
text-only training, no reference images. ``text_train_steps < iterations`` turns the injection on; with the paper's 200
text-only steps our SD1.5 run lost all image quality (COCO CLIP score 14, against 26 without erasure).
See docs/repro/tokenerase.md for the other points where the paper and the code differ.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler
from einops import rearrange
from pydantic import BaseModel, ConfigDict, Field

from ceu.methods.salun import _load_or_generate_latents
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": False,
    "preserve": False,
    "anchor": True,
}


class HParams(BaseModel):
    """Defaults are upstream's README command and ``data/Van_Gogh.yaml``; the inference scale is the paper's."""

    model_config = ConfigDict(extra="forbid")

    iterations: int = Field(default=500, ge=1)
    text_train_steps: int = Field(default=500, ge=0)  # paper: 200, see the module docstring
    lr: float = Field(default=5e-4, gt=0.0)
    guidance_scale: float = 4.0
    initializer_token: str = "art"
    # Upstream's "unconditional" prompt, the paper's safe surrogate. The neutral prompt is spec.anchor.
    surrogate: str = "artistic style, painterly, expressive"
    # How the injection works where the authors' code, which never ran it, differs from the paper: noise the reference at
    # the training step (Eq. 4) and put no +1 on its attention logits (Eq. 6). False follows the code.
    paper_injection: bool = False
    default_inference_scale: float = 2.0
    ddim_steps: int = Field(default=50, ge=2)
    reference_dir: str | None = None  # images of the concept; None generates them with the base model
    num_ref_images: int = Field(default=500, ge=1)


def append_token(tokenizer: Any, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn the ids of ``p`` into those of ``"p, <token>"``; also return the mask of the token's positions.

    An empty prompt is left alone: it is the unconditional branch, which upstream encodes without the token. A prompt of
    74 or 75 tokens loses the token to truncation, as upstream, and so is NOT protected.
    """
    eos = tokenizer.eos_token_id
    out, where = input_ids.clone(), torch.zeros_like(input_ids, dtype=torch.bool)
    room = input_ids.shape[1] - 2
    for b, row in enumerate(input_ids.tolist()):
        content = row[1 : row.index(eos, 1)] if eos in row[1:] else row[1:]
        if not content or len(content) == room:
            continue
        # CLIP joins neighbouring punctuation ("cat." + "," is "cat", ".,"), so the last word is tokenized again.
        words = tokenizer.convert_ids_to_tokens(content)
        start = len(content) - 1
        while start > 0 and not words[start - 1].endswith("</w>"):
            start -= 1
        last = tokenizer.decode(content[start:]).strip()
        if not last or any(c.isalnum() for c in last):
            start, last = len(content), ""
        comma = tokenizer(last + ",", add_special_tokens=False).input_ids
        content = (content[:start] + comma + [comma[-1]])[:room]  # the last id only holds the token's place
        if start + len(comma) < room:
            where[b, 1 + start + len(comma)] = True
        ids = [row[0], *content, eos]
        ids += [tokenizer.pad_token_id] * (len(row) - len(ids))
        out[b] = torch.tensor(ids)
    return out, where


class EraserToken:
    """Hooks that append the token to every prompt given to ``backbone.text_encoder`` and scale its output."""

    def __init__(self, backbone: Any, vec: torch.Tensor, scale: float) -> None:
        if vec.ndim != 1:
            raise ValueError("this TokenErase artifact is from the old, wrong implementation; train it again")
        self.vec, self.scale = vec, scale
        self._tokenizer = backbone.tokenizer
        self._where: torch.Tensor | None = None
        encoder = backbone.text_encoder
        self._handles = [
            encoder.register_forward_pre_hook(self._append, with_kwargs=True),
            encoder.get_input_embeddings().register_forward_hook(self._embed),
            getattr(encoder, "text_model", encoder).final_layer_norm.register_forward_hook(self._rescale),
        ]

    def _append(self, _mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        ids, self._where = append_token(self._tokenizer, args[0] if args else kwargs["input_ids"])
        return ((ids, *args[1:]), kwargs) if args else (args, {**kwargs, "input_ids": ids})

    def _embed(self, _mod: nn.Module, _args: Any, out: torch.Tensor) -> torch.Tensor:
        return out if self._where is None else torch.where(self._where[..., None], self.vec.to(out), out)

    def _rescale(self, _mod: nn.Module, _args: Any, out: torch.Tensor) -> torch.Tensor:
        where, self._where = self._where, None
        return out if where is None else torch.where(where[..., None], self.scale * out, out)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def install_tokenerase_hook(backbone: Any, vec: torch.Tensor, scale: float) -> EraserToken:
    token = EraserToken(backbone, vec, scale)
    backbone.text_encoder._ceu_tokenerase = token
    return token


def remove_tokenerase_hooks(backbone: Any) -> None:
    token = getattr(backbone.text_encoder, "_ceu_tokenerase", None)
    if token is not None:
        token.remove()
        backbone.text_encoder._ceu_tokenerase = None


class VisualInjection:
    """Self-attention processor. When on, the last batch row is the reference and the row before it also attends to it.

    Equals upstream's MRSA with ``style_fidelity`` 1 (the unconditional row keeps its own attention) and one full mask.
    Upstream adds the mask to the reference logits, so they carry a bias of +1 that the paper's Eq. 6 does not show.
    """

    on = False

    def __init__(self, bias: float) -> None:
        self.bias = bias

    def __call__(self, attn: Any, hidden_states: torch.Tensor, *_args: Any, **_kwargs: Any) -> torch.Tensor:
        q, k, v = (
            rearrange(proj(hidden_states), "b n (h d) -> b h n d", h=attn.heads)
            for proj in (attn.to_q, attn.to_k, attn.to_v)
        )
        out = F.scaled_dot_product_attention(q, k, v)
        if self.on:
            n = q.shape[2]
            bias = torch.cat([q.new_zeros(n), q.new_full((n,), self.bias)]).expand(n, -1)
            k_both, v_both = (torch.cat([x[-2:-1], x[-1:]], dim=2) for x in (k, v))
            injected = F.scaled_dot_product_attention(q[-2:-1], k_both, v_both, attn_mask=bias)
            out = torch.cat([out[:-2], injected, out[-1:]])
        return attn.to_out[1](attn.to_out[0](rearrange(out, "b h n d -> b n (h d)")))


def run(backbone: Any, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train the token and leave it attached to ``backbone``; no model weight changes."""
    t0 = time.perf_counter()
    anchors = [spec.anchor] if isinstance(spec.anchor, str) else list(spec.anchor)
    if len(anchors) > 1:
        raise ValueError("TokenErase takes one anchor (the neutral prompt)")
    target = spec.erase[0]
    neutral = "".join(anchors).strip() or hp.surrogate  # upstream's default when the yaml has no neutral prompt
    init_ids = backbone.tokenizer(hp.initializer_token, add_special_tokens=False).input_ids
    if len(init_ids) != 1:
        raise ValueError(f"initializer_token must be a single token, got {hp.initializer_token!r}")

    unet, dtype, device = backbone.unet, backbone.dtype, backbone.device
    unet.requires_grad_(False)
    backbone.text_encoder.requires_grad_(False)
    remove_tokenerase_hooks(backbone)
    size = int(unet.config.sample_size)
    references = None
    if hp.iterations > hp.text_train_steps:
        references, _ = _load_or_generate_latents(
            backbone,
            prompts=[target],
            num_images=hp.num_ref_images,
            data_dir=hp.reference_dir,
            image_size=size * 2 ** (len(backbone.vae.config.block_out_channels) - 1),
            sampling_steps=50,
            guidance_scale=7.5,
            sample_batch_size=8,
            vae_scale_latents=True,
            seed=spec.seed,
        )

    cond = {p: backbone.encode([p]).tokens for p in (target, neutral, hp.surrogate)}
    vec = nn.Parameter(backbone.text_encoder.get_input_embeddings().weight[init_ids[0]].detach().clone().float())
    token = install_tokenerase_hook(backbone, vec, 1.0)
    optimizer = torch.optim.AdamW([vec], lr=hp.lr, weight_decay=1e-2)
    scheduler = DDPMScheduler.from_config(backbone.scheduler.config)

    original_processors = dict(unet.attn_processors)
    injection = VisualInjection(0.0 if hp.paper_injection else 1.0)
    last_six = [n for n in original_processors if n.startswith("up_blocks") and "attn1" in n][-6:]
    unet.set_attn_processor({**original_processors, **{n: injection for n in last_six}})

    def eps(z: torch.Tensor, t: torch.Tensor, conds: list[torch.Tensor], ref: torch.Tensor | None) -> torch.Tensor:
        """One noise prediction per condition, with ``ref`` injected into the last one."""
        n = len(conds)
        x = z.expand(n, -1, -1, -1)
        if ref is not None:
            x, conds = torch.cat([x, ref]), [*conds, cond[target]]
        injection.on = ref is not None
        return unet(x, t, encoder_hidden_states=torch.cat(conds)).sample[:n]

    random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    losses: list[float] = []
    try:
        for step in range(hp.iterations):
            ref = None
            if step >= hp.text_train_steps:
                ref = references[random.randrange(len(references))][None].to(device, dtype)
            token.scale = float(random.choice([0, 1, 2]))
            k = int(torch.randint(1, hp.ddim_steps, (1,)))
            z = torch.randn(1, unet.config.in_channels, size, size).to(device, dtype)
            with torch.no_grad():
                erased = backbone.encode([target]).tokens
                scheduler.set_timesteps(hp.ddim_steps, device=device)
                for t in scheduler.timesteps[:k]:
                    noisy_ref = None if ref is None else scheduler.add_noise(ref, torch.randn_like(ref), t[None])
                    e_uncond, e_cond = eps(z, t, [cond[hp.surrogate], erased], noisy_ref).chunk(2)
                    z = scheduler.step(e_uncond + 3.0 * (e_cond - e_uncond), t, z).prev_sample

                scheduler.set_timesteps(1000, device=device)
                t = scheduler.timesteps[k * 1000 // hp.ddim_steps]
                # Upstream gives the reference latent without noise here, unlike in the rollout and in the paper.
                if ref is not None and hp.paper_injection:
                    ref = scheduler.add_noise(ref, torch.randn_like(ref), t[None])
                e_target = eps(z, t, [cond[target]], ref)
                e_neutral, e_surrogate = eps(z, t, [cond[neutral], cond[hp.surrogate]], None).chunk(2)
                goal = e_neutral - token.scale * hp.guidance_scale * (e_target - e_surrogate)

            pred = eps(z, t, [backbone.encode([target], grad=True).tokens], ref)
            loss = F.mse_loss(pred.float(), goal.float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if (step + 1) % 50 == 0:
                logger.info("step %d/%d loss %.5f", step + 1, hp.iterations, sum(losses[-50:]) / 50)
    finally:
        unet.set_attn_processor(original_processors)

    token.vec, token.scale = vec.detach(), hp.default_inference_scale
    return {
        "edited": [],
        "hook_config": {
            "method": "tokenerase",
            "concepts": [target],
            "default_inference_scale": hp.default_inference_scale,
        },
        "hook_tensors": {"eraser_token_embed": token.vec.cpu()},
        "metrics": {
            "loss_initial": losses[0],
            "loss_final": losses[-1],
            "token_norm": float(token.vec.norm()),
            "wall_s": time.perf_counter() - t0,
        },
    }
