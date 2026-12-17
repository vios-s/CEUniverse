# MIT License — Copyright (c) 2026 CEUniverse authors
"""MCE, "Minimalist Concept Erasure in Generative Models" (Zhang et al., ICML 2025, arXiv:2507.13386).

Ported from the authors' code, ``YaNgZhAnG-V5/minimalist_concept_erasure`` @ d178324:
``scripts/train.py`` (loop, loss, gradient through the sampler), ``src/diffsolver/hooks/{base,ff_hooks,norm_hook}.py``
(gates), ``utils/utils.py`` (hard-concrete), ``data/{promptdataset,data_prepare}.py`` (pairs, FlowEdit targets),
``utils/utils_train.py`` and ``utils/clip.py`` (prompt filter), ``configs/flux.yaml`` (defaults).
Upstream states no licence; permission from the authors is pending.

One gate per neuron is learned on the FFN activations and the context AdaLN output of the FLUX double-stream blocks. The
loss compares only the final latents of the few-step sampler, and the gradient runs back through all steps. After
training a neuron is kept if its gate parameter is above 0, else it is cut.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.flux_mmdit import FluxBackbone, set_flux_scheduler_timesteps
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": True, "anchor": True}
FAMILIES = {"flux_mmdit"}


class HParams(BaseModel):
    """Defaults of ``configs/flux.yaml``, except ``templates``, which upstream keeps in its code."""

    model_config = ConfigDict(extra="forbid")

    # Sentences with "{}" where the concept goes: a list, or a text file with one per line.
    templates: list[str] | str = Field(default_factory=lambda: ["{}"])
    size: int = Field(default=40, ge=1)  # at most this many erase prompts, and as many keep prompts
    # FLUX.1-dev folder for the FlowEdit targets. None: the target is the base model's own output for the neutral prompt.
    flowedit_model: str | None = "black-forest-labs/FLUX.1-dev"
    filter_ratio: float = Field(default=0.9, ge=0.0, le=1.0)  # 1 keeps every pair and needs no CLIP
    clip_pretrained: str = "datacomp_xl_s13b_b90k"  # open_clip tag or weight file, ViT-B-16
    epochs: int = Field(default=5, ge=1)
    accumulate: int = Field(default=4, ge=1)
    num_steps: int = Field(default=5, ge=1)
    resolution: int = Field(default=1024, ge=16)
    beta: float = Field(default=0.1, ge=0.0)
    ff_lr: float = Field(default=0.5, ge=0.0)
    norm_lr: float = Field(default=0.5, ge=0.0)
    init_lambda: float = 3.0
    masking_eps: float = Field(default=0.5, gt=0.0)
    # Last (epoch, row) to train, both from 0, as in upstream's checkpoint names ``epoch_1_step_24``. None: train to the end.
    stop_at: tuple[int, int] | None = None
    # Folder with the authors' ff.pt and norm.pt. If set, nothing is trained and the prompts have no effect.
    pretrained_path: str | None = None


def hard_concrete(p: torch.Tensor, eps: float, beta: float = 0.83, eta: float = 1.1, gamma: float = -0.1) -> torch.Tensor:
    u = torch.rand(p.shape).to(p.device)
    s = torch.sigmoid((torch.log(u + eps) - torch.log(1 - u + eps) + p) / beta)
    return (s * (eta - gamma) + gamma).clamp(0, 1)


def gated_layers(transformer: nn.Module) -> dict[str, nn.Module]:
    """FFN activations, then context AdaLN projections, each in forward order."""
    ff = {n: m.net[0] for n, m in transformer.named_modules() if n.split(".")[-1] in ("ff", "ff_context")}
    norm = {n: m.linear for n, m in transformer.named_modules() if n.split(".")[-1] == "norm1_context"}
    return {**ff, **norm}


def install_gates(backbone: FluxBackbone, mask: Callable[[str], torch.Tensor], names: list[str]) -> None:
    """Multiply each named layer's output by ``mask(name)``, replacing gates installed before."""
    for handle in getattr(backbone, "_mce_handles", []):
        handle.remove()
    layers = gated_layers(backbone.transformer)
    backbone._mce_handles = [
        layers[n].register_forward_hook(lambda _m, _i, out, n=n: (out * mask(n)).to(out.dtype)) for n in names
    ]


def attach(backbone: FluxBackbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Install saved masks (used by ``ceu.eval.artifacts``)."""
    masks = {n: tensors[n].to(backbone.device, backbone.dtype) for n in cfg["layers"]}
    install_gates(backbone, masks.__getitem__, cfg["layers"])


def backprop_through_sampler(
    step: Callable[[int, torch.Tensor], torch.Tensor],
    latents: list[torch.Tensor],
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    params: list[torch.Tensor],
) -> float:
    """Add dloss/dparams to ``.grad``, redoing one sampler step at a time so that memory does not grow with the steps."""
    last = latents[-1].detach().requires_grad_()
    loss = loss_fn(last)
    (grad,) = torch.autograd.grad(loss, last)
    for i in reversed(range(len(latents) - 1)):
        x = latents[i].detach().requires_grad_()
        *param_grads, grad = torch.autograd.grad(step(i, x), [*params, x], grad_outputs=grad)
        for p, g in zip(params, param_grads):
            p.grad = g if p.grad is None else p.grad + g
    return float(loss.detach())


def decode(pipe: FluxPipeline, packed: torch.Tensor, size: int) -> Image.Image:
    z = pipe._unpack_latents(packed, size, size, pipe.vae_scale_factor)
    z = z / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    return pipe.image_processor.postprocess(pipe.vae.decode(z, return_dict=False)[0])[0]


@torch.no_grad()
def flowedit(
    pipe: FluxPipeline, image: Image.Image, src_prompt: str, tar_prompt: str,
    *, steps: int = 28, n_max: int = 24, src_guidance: float = 1.5, tar_guidance: float = 5.5,
) -> torch.Tensor:
    """Edit ``image`` from the source to the target prompt with FlowEdit; returns packed latents."""
    device = pipe.transformer.device
    pixels = pipe.image_processor.preprocess(image).to(device, pipe.vae.dtype)
    z = pipe.vae.encode(pixels).latent_dist.mode()
    z = (z - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    x_src = pipe._pack_latents(z, *z.shape)
    img_ids = pipe._prepare_latent_image_ids(z.shape[0], z.shape[2] // 2, z.shape[3] // 2, device, z.dtype)
    set_flux_scheduler_timesteps(pipe.scheduler, steps, device, image_seq_len=x_src.shape[1])
    conds = [pipe.encode_prompt(p, None, device=device) for p in (src_prompt, tar_prompt)]

    def velocity(x: torch.Tensor, t: torch.Tensor, cond: tuple[torch.Tensor, ...], scale: float) -> torch.Tensor:
        tokens, pooled, txt_ids = cond
        guidance = torch.tensor([scale], device=device) if pipe.transformer.config.guidance_embeds else None
        return pipe.transformer(
            hidden_states=x, timestep=t.expand(1) / 1000, guidance=guidance, pooled_projections=pooled,
            encoder_hidden_states=tokens, txt_ids=txt_ids, img_ids=img_ids, return_dict=False,
        )[0]

    edit = x_src.clone()
    sigmas = pipe.scheduler.sigmas
    for i, t in enumerate(pipe.scheduler.timesteps):
        if steps - i > n_max:
            continue
        noisy_src = (1 - sigmas[i]) * x_src + sigmas[i] * torch.randn_like(x_src)
        noisy_tar = edit + noisy_src - x_src
        delta = velocity(noisy_tar, t, conds[1], tar_guidance) - velocity(noisy_src, t, conds[0], src_guidance)
        edit = (edit.float() + (sigmas[i + 1] - sigmas[i]) * delta).to(delta.dtype)
    return edit


@torch.no_grad()
def background_gaps(
    pairs: list[tuple[Image.Image, Image.Image]], backgrounds: list[str], pretrained: str, device: torch.device
) -> list[float]:
    """|CLIP(concept image, background) - CLIP(target image, background)|: how much the two backgrounds differ."""
    import open_clip

    # Upstream scores with the training transform (random crop), not the evaluation one.
    model, transform, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=pretrained)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    gaps = []
    for pair, text in zip(pairs, backgrounds):
        txt = F.normalize(model.encode_text(tokenizer(text).to(device)), dim=-1)
        src, tar = (F.normalize(model.encode_image(transform(im)[None].to(device)), dim=-1) for im in pair)
        gaps.append(abs(float(src @ txt.T) - float(tar @ txt.T)))
    return gaps


def select_pairs(gaps: list[float], ratio: float) -> list[int]:
    """Indices kept by the filter; upstream takes the quantile over erase and keep rows, keep rows scoring 0."""
    threshold = torch.quantile(torch.tensor([*gaps, *([0.0] * len(gaps))]), ratio)
    kept = [i for i, g in enumerate(torch.tensor(gaps)) if g <= threshold]
    return kept or [gaps.index(min(gaps))]  # a single pair can lie above its own quantile


def _erase_prompts(spec: RunSpec, hp: HParams) -> list[tuple[str, str, str]]:
    """(prompt, neutral prompt, background) per template; several concepts take turns, as upstream's synonyms do."""
    templates = hp.templates
    if isinstance(templates, str):
        templates = [t for t in Path(templates).read_text(encoding="utf-8").splitlines() if t.strip()]
    anchors = [spec.anchor] if isinstance(spec.anchor, str) else list(spec.anchor)
    if len(anchors) == 1:
        anchors *= len(spec.erase)
    if len(anchors) != len(spec.erase) or not all(a.strip() for a in anchors):
        raise ValueError("MCE needs a neutral concept for the erased one: one anchor, or one per erase concept.")
    if not all("{}" in t for t in templates):
        raise ValueError('every MCE template needs "{}" where the concept goes')
    if len(templates[: hp.size]) < len(spec.erase):
        raise ValueError(f"MCE needs at least one template per erase concept, got {len(templates[: hp.size])}")
    rows = []
    for i, t in enumerate(templates[: hp.size]):
        concept, anchor = spec.erase[i % len(spec.erase)], anchors[i % len(anchors)]
        rows.append((t.replace("{}", concept), t.replace("{}", anchor), t.replace("{}", "")))
    if len(spec.preserve) < len(rows):
        raise ValueError(f"MCE pairs every erase prompt with a keep prompt: {len(rows)} > {len(spec.preserve)}")
    return rows


def _load_released(path: str, layers: dict[str, nn.Module], device: torch.device) -> dict[str, torch.Tensor]:
    values = [v.detach() for f in ("ff.pt", "norm.pt") for v in torch.load(Path(path) / f, weights_only=True, map_location=device)]
    widths = [getattr(m, "proj", m).out_features for m in layers.values()]
    if [v.numel() for v in values] != widths:
        raise ValueError(f"the masks in {path} do not fit this transformer")
    return dict(zip(layers, values))


def run(backbone: FluxBackbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    t0 = time.perf_counter()
    transformer, device = backbone.transformer, backbone.device
    layers = gated_layers(transformer)
    metrics: dict[str, Any] = {}
    if hp.pretrained_path is not None:
        lambs = _load_released(hp.pretrained_path, layers, device)
    else:
        lambs = _train(backbone, spec, hp, logger, layers, metrics)

    masks = {n: (v > 0).float() for n, v in lambs.items()}
    attach(backbone, {"layers": list(masks)}, masks)
    for kind, names in (("ff", [n for n in masks if "norm" not in n]), ("norm", [n for n in masks if "norm" in n])):
        metrics[f"pruned_share_{kind}"] = 1.0 - float(torch.cat([masks[n] for n in names]).mean())
    metrics["wall_s"] = round(time.perf_counter() - t0, 2)
    logger.info("MCE done: %s", metrics)
    return {"edited": [], "hook_config": {"layers": list(masks)}, "hook_tensors": masks, "metrics": metrics}


def _train(
    backbone: FluxBackbone, spec: RunSpec, hp: HParams, logger: logging.Logger,
    layers: dict[str, nn.Module], metrics: dict[str, Any],
) -> dict[str, torch.Tensor]:
    erase_rows = _erase_prompts(spec, hp)
    keep_prompts = spec.preserve[: len(erase_rows)]
    if backbone.vae is None:
        raise RuntimeError("MCE needs the VAE")
    device, transformer = backbone.device, backbone.transformer
    for module in (transformer, backbone.vae, *backbone.text_encoders()):
        module.eval().requires_grad_(False)

    # Upstream restarts the generator with the same seed for every prompt: there is one initial noise.
    (_, seq_len, channels), _ = backbone.default_packed_latent_shape(1, size=hp.resolution)
    side = 2 * round(seq_len**0.5)
    noise = torch.randn(
        (1, channels // 4, side, side), generator=torch.Generator(device).manual_seed(spec.seed),
        device=device, dtype=backbone.dtype,
    )
    noise = FluxPipeline._pack_latents(noise, *noise.shape)
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(backbone.scheduler.config)
    set_flux_scheduler_timesteps(scheduler, hp.num_steps, device, image_seq_len=seq_len)
    sigmas, timesteps = scheduler.sigmas, scheduler.timesteps

    def sampler_step(cond: Any) -> Callable[[int, torch.Tensor], torch.Tensor]:
        def step(i: int, x: torch.Tensor) -> torch.Tensor:
            v = backbone.predict(x, timesteps[i], cond)
            return (x.float() + (sigmas[i + 1] - sigmas[i]) * v).to(v.dtype)

        return step

    @torch.no_grad()
    def rollout(cond: Any) -> list[torch.Tensor]:
        xs, step = [noise], sampler_step(cond)
        for i in range(hp.num_steps):
            xs.append(step(i, xs[-1]))
        return xs

    erase_conds = [backbone.encode([src]) for src, _, _ in erase_rows]
    keep_conds = [backbone.encode([p]) for p in keep_prompts]
    neutral_conds = [backbone.encode([neutral]) for _, neutral, _ in erase_rows] if hp.flowedit_model is None else []
    # The text encoders are not needed again before the end (upstream leaves them on the GPU).
    for encoder in backbone.text_encoders():
        encoder.to("cpu")

    install_gates(backbone, {}.__getitem__, [])  # the targets come from the base model
    keep_targets = [rollout(c)[-1] for c in keep_conds]
    pipe = FluxPipeline(
        scheduler=scheduler, vae=backbone.vae, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None,
        transformer=transformer,
    )
    size = side // 2 * pipe.vae_scale_factor * 2
    with torch.no_grad():
        src_images = [decode(pipe, rollout(c)[-1], size) for c in erase_conds]
        if hp.flowedit_model is None:
            erase_targets = [rollout(c)[-1] for c in neutral_conds]
        else:
            editor = FluxPipeline.from_pretrained(
                hp.flowedit_model, dtype=backbone.dtype, local_files_only=True
            ).to(device)
            erase_targets = [flowedit(editor, im, src, tar) for im, (src, tar, _) in zip(src_images, erase_rows)]
            del editor
            if device.type == "cuda":
                torch.cuda.empty_cache()
        kept = list(range(len(erase_rows)))
        if hp.filter_ratio < 1:
            pairs = [(im, decode(pipe, z, size)) for im, z in zip(src_images, erase_targets)]
            gaps = background_gaps(pairs, [bg for _, _, bg in erase_rows], hp.clip_pretrained, device)
            kept = select_pairs(gaps, hp.filter_ratio)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    # Erase and keep rows alternate; a dropped erase row takes its keep row with it.
    rows = [r for i in kept for r in ((erase_conds[i], erase_targets[i], 1.0), (keep_conds[i], keep_targets[i], hp.beta))]
    logger.info("MCE: %d gated layers, %d of %d pairs kept by the filter", len(layers), len(kept), len(erase_rows))

    lambs = {
        n: torch.full((getattr(m, "proj", m).out_features,), hp.init_lambda, device=device, requires_grad=True)
        for n, m in layers.items()
    }
    params = list(lambs.values())
    optimizer = torch.optim.AdamW([
        {"params": [v for n, v in lambs.items() if "norm" not in n], "lr": hp.ff_lr},
        {"params": [v for n, v in lambs.items() if "norm" in n], "lr": hp.norm_lr},
    ])
    # Every forward pass draws new gates, so the redone steps in the backward pass differ from the rollout, as upstream.
    install_gates(backbone, lambda n: hard_concrete(lambs[n], hp.masking_eps), list(lambs))
    losses: list[tuple[float, float]] = []

    def train_rows() -> None:
        for epoch in range(hp.epochs):
            for idx, (cond, target, weight) in enumerate(rows):
                loss = backprop_through_sampler(
                    sampler_step(cond), rollout(cond),
                    lambda x: F.mse_loss(x, target) * weight / hp.accumulate, params,
                )
                losses.append((loss * hp.accumulate, float(idx % 2)))
                # Upstream's schedule: the first update has one row, and rows left at the end of an epoch carry over.
                if idx % hp.accumulate == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    logger.info("epoch %d row %d loss %.5f", epoch, idx, losses[-1][0])
                if hp.stop_at is not None and (epoch, idx) >= hp.stop_at:
                    return

    train_rows()
    for encoder in backbone.text_encoders():
        encoder.to(device)
    metrics.update(
        n_pairs=len(kept),
        n_rows_trained=len(losses),
        loss_erase_first=losses[0][0],
        loss_erase_last=[v for v, keep in losses if not keep][-1],
    )
    return {n: v.detach() for n, v in lambs.items()}
