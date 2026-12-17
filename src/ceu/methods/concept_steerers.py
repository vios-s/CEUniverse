# MIT License — Copyright (c) 2026 CEUniverse authors
"""Concept Steerers (k-sparse autoencoder steering of CLIP text-encoder activations).

Ported from the authors' code for Kim and Ghadiyaram, arXiv:2501.19066:
``kim-dahye/steerers`` at commit 52442c4f2ad1fe1f8cdca96714a376e18d424b98, files
``collect_features/collect_i2p_sd14.py`` (activations), ``training/k_sparse_autoencoder.py``,
``training/sd_activations_store.py`` and ``train_ksae.py`` (k-SAE training), ``unsafe_gen_sd14.py`` and
``utils/hooks.py`` (steering). Upstream states no licence; permission from the authors is pending.

A k-SAE is trained on the residual stream of one text-encoder layer over a prompt file (I2P upstream). To steer,
the concept prompt is encoded by the k-SAE without top-k, decoded without the bias, scaled by ``strength`` and added
token by token to that layer's output; the unconditional branch gets the opposite sign. No weight is edited.

SDXL follows ``collect_features/collect_i2p_sdxl.py`` and the split in ``utils/hooks.py``: one k-SAE on the joined outputs of
layer 10 of the first and layer 28 of the second text encoder. Upstream publishes no k-SAE training or generation settings for it.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file

from ceu.backbones.base import Backbone
from ceu.eval.prompts import load_prompt_csv
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}

ADAM_EPS = 6.25e-10
INIT_BATCHES = 8  # batches used for the initial pre_bias and the loss scale


class HParams(BaseModel):
    """Defaults of ``scripts/train_sd14_i2p.sh`` and ``scripts/nudity_gen_sd14.sh``."""

    model_config = ConfigDict(extra="forbid")

    # Trained k-SAE to reuse: hook_tensors.safetensors of an earlier run, or an upstream state_dict.pth.
    sae_checkpoint_path: str | None = None
    # Otherwise the k-SAE is trained on these prompts: a CSV file with a "prompt" column (I2P upstream), or a list.
    train_prompts: str | list[str] | None = None
    layer: int = Field(default=9, ge=0)  # zero-based text-encoder layer; upstream uses 10 for SDXL
    layer_2: int = Field(default=28, ge=0)  # SDXL only: layer of the second text encoder
    expansion_factor: int = Field(default=4, ge=1)
    k: int = Field(default=32, ge=1)
    auxk: int = Field(default=256, ge=1)
    auxk_coef: float = Field(default=1 / 32, ge=0.0)
    dead_toks_threshold: int = Field(default=10_000_000, ge=1)
    lr: float = Field(default=4e-4, gt=0.0)
    batch_size: int = Field(default=4096, ge=1)
    total_training_tokens: int = Field(default=400_000_000, ge=1)
    strength: float = -0.5  # negative removes the concept; the authors use -0.7 on the attack sets


class SparseAutoencoder(nn.Module):
    """Upstream's k-SAE; the parameter and buffer names match its checkpoints."""

    def __init__(self, d_model: int, d_sae: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(d_model, d_sae, bias=False)
        self.decoder = nn.Linear(d_sae, d_model, bias=False)
        self.pre_bias = nn.Parameter(torch.zeros(d_model))
        self.latent_bias = nn.Parameter(torch.zeros(d_sae))
        self.register_buffer("stats_last_nonzero", torch.zeros(d_sae, dtype=torch.long))
        self.decoder.weight.data = self.encoder.weight.data.T.clone()
        self.normalize_decoder()

    def normalize_decoder(self) -> None:
        self.decoder.weight.data /= self.decoder.weight.data.norm(dim=0)

    def encode_without_topk(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x - self.pre_bias) + self.latent_bias)

    def decode_sparse(self, inds: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        return F.embedding_bag(inds, self.decoder.weight.T, per_sample_weights=vals, mode="sum") + self.pre_bias

    def loss(
        self, x: torch.Tensor, *, k: int, auxk: int, auxk_coef: float, dead_steps_threshold: int, mse_scale: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the reconstruction and the training loss, and update the dead-latent counters."""
        # As upstream, the target is the centred x while the reconstruction includes pre_bias.
        x = x - self.pre_bias
        latents = self.encoder(x) + self.latent_bias
        vals, inds = torch.topk(latents, k=k, dim=-1)
        with torch.no_grad():
            fired = torch.zeros_like(self.stats_last_nonzero)
            fired.scatter_add_(0, inds.reshape(-1), (vals > 1e-3).to(fired.dtype).reshape(-1))
            self.stats_last_nonzero *= 1 - fired.clamp(max=1)
            self.stats_last_nonzero += 1
        recons = self.decode_sparse(inds, torch.relu(vals))
        mse_loss = mse_scale * F.mse_loss(recons, x)

        if x.shape[0] == 1:  # the auxiliary loss is normalised by the batch variance
            return recons, mse_loss
        dead = self.stats_last_nonzero > dead_steps_threshold
        aux_vals, aux_inds = torch.topk(latents * dead, k=auxk, dim=-1)
        aux_recons = self.decode_sparse(aux_inds, torch.relu(aux_vals))
        residual = x - recons.detach() + self.pre_bias.detach()
        aux_loss = F.mse_loss(aux_recons, residual) / F.mse_loss(residual.mean(dim=0).expand_as(residual), residual)
        return recons, mse_loss + (auxk_coef * aux_loss).nan_to_num(0)


@torch.no_grad()
def geometric_median(points: torch.Tensor, eps: float = 1e-6, maxiter: int = 100, ftol: float = 1e-20) -> torch.Tensor:
    """Weiszfeld iteration, as ``train_ksae.compute_geometric_median`` with unit weights."""
    median = points.mean(dim=0)
    objective = torch.linalg.norm(points - median, dim=1).sum()
    for _ in range(maxiter):
        previous = objective
        weights = 1 / torch.clamp(torch.linalg.norm(points - median, dim=1), min=eps)
        median = (points * (weights / weights.sum())[:, None]).sum(dim=0)
        objective = torch.linalg.norm(points - median, dim=1).sum()
        if abs(previous - objective) <= ftol * objective:
            break
    return median


def _batches(acts: torch.Tensor, batch_size: int) -> Iterator[torch.Tensor]:
    """Endless shuffled epochs; the last batch of an epoch may be smaller."""
    while True:
        yield from (acts[idx] for idx in torch.randperm(len(acts), device=acts.device).split(batch_size))


def train_sae(acts: torch.Tensor, hp: HParams, logger: logging.Logger) -> tuple[SparseAutoencoder, dict[str, float]]:
    """Train the k-SAE on ``acts`` ``[N, d_model]`` (``train_ksae.train_ksae_on_sd``)."""
    sae = SparseAutoencoder(acts.shape[1], acts.shape[1] * hp.expansion_factor).to(acts.device)
    batches = _batches(acts, hp.batch_size)
    sample = torch.cat([next(batches) for _ in range(INIT_BATCHES)])
    sae.pre_bias.data = geometric_median(sample[:32768])
    mse_scale = (1 / ((sample.mean(dim=0) - sample) ** 2).mean()).item()

    optimizer = torch.optim.Adam(sae.parameters(), lr=hp.lr, eps=ADAM_EPS, fused=True)
    steps = -(-hp.total_training_tokens // hp.batch_size)
    stats: dict[str, float] = {}
    for step in range(1, steps + 1):
        x = next(batches)
        optimizer.zero_grad()
        recons, loss = sae.loss(
            x,
            k=hp.k,
            auxk=hp.auxk,
            auxk_coef=hp.auxk_coef,
            dead_steps_threshold=hp.dead_toks_threshold // hp.batch_size,
            mse_scale=mse_scale,
        )
        loss.backward()
        # Upstream's order: the decoder is normalised before the update, not after it.
        sae.normalize_decoder()
        weight, grad = sae.decoder.weight.data, sae.decoder.weight.grad
        grad -= (weight * grad).sum(dim=0) * weight
        optimizer.step()

        if step % 5000 == 0 or step == steps:
            with torch.no_grad():
                explained = 1 - (x - recons).var(dim=0, unbiased=False) / (x.var(dim=0, unbiased=False) + 1e-8)
                dead = sae.stats_last_nonzero > hp.dead_toks_threshold // hp.batch_size
            stats = {
                "sae_loss": loss.item(),
                "sae_explained_variance": explained.mean().item(),
                "sae_dead_fraction": dead.float().mean().item(),
            }
            logger.info("k-SAE step %d/%d %s", step, steps, stats)
    return sae, {"sae_steps": steps, **stats}


def load_sae(path: str, d_model: int) -> SparseAutoencoder:
    """Load a k-SAE saved by :func:`run` or by upstream's ``save_to_disk``."""
    if Path(path).suffix == ".safetensors":
        state = {k.removeprefix("sae."): v for k, v in load_file(path).items() if k.startswith("sae.")}
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    d_sae, d_in = state["encoder.weight"].shape
    if d_in != d_model:
        raise ValueError(f"k-SAE input width {d_in} differs from the text encoder's hidden size {d_model}")
    sae = SparseAutoencoder(d_model, d_sae)
    sae.load_state_dict(state)
    return sae


def _layers(backbone: Backbone, *indices: int) -> list[nn.Module]:
    """The steered layer of each text encoder."""
    return [getattr(te, "text_model", te).encoder.layers[i] for te, i in zip(backbone.text_encoders(), indices)]


def _hidden(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output  # older transformers return a tuple


def collect_activations(backbone: Backbone, prompts: list[str], *layers: int) -> torch.Tensor:
    """Return the joined layer outputs for every prompt, all token positions: ``[len(prompts), L, D]`` in float32."""
    modules = _layers(backbone, *layers)
    chunks: list[list[torch.Tensor]] = [[] for _ in modules]
    handles = [
        m.register_forward_hook(lambda _m, _i, out, c=c: c.append(_hidden(out).float())) for m, c in zip(modules, chunks)
    ]
    try:
        for start in range(0, len(prompts), 64):
            backbone.encode(prompts[start : start + 64], grad=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat([torch.cat(c) for c in chunks], dim=-1)


def remove_steering_hooks(backbone: Backbone) -> None:
    handles = getattr(backbone, "_concept_steerers_handles", ())
    for handle in handles:
        handle.remove()
    if handles and backbone.family == "sdxl_unet":
        backbone.default_negative_prompt = None
    backbone._concept_steerers_handles = ()


def attach(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Add ``strength * steering_feature`` to the layer output, with the opposite sign for the empty prompt.

    Upstream tells the branches apart by call order (first call conditional, later calls unconditional), which needs
    new hooks for every image. Here a row whose prompt is empty is the unconditional one.
    """
    remove_steering_hooks(backbone)
    shift = float(cfg["strength"]) * tensors["steering_feature"].to(backbone.device)
    eos_id = int(backbone.tokenizer.eos_token_id)
    encoders = backbone.text_encoders()
    shifts = shift.split([te.config.hidden_size for te in encoders], dim=-1)
    handles: list[Any] = []
    for encoder, layer, part in zip(encoders, _layers(backbone, int(cfg["layer"]), int(cfg.get("layer_2", 0))), shifts):
        handles += _steer_encoder(encoder, layer, part, eos_id)
    backbone._concept_steerers_handles = tuple(handles)
    if backbone.family == "sdxl_unet":
        backbone.default_negative_prompt = ""  # SDXL would use zeros instead of encoding the empty prompt


def _steer_encoder(encoder: nn.Module, layer: nn.Module, shift: torch.Tensor, eos_id: int) -> tuple[Any, Any]:
    state: dict[str, torch.Tensor] = {}

    def read_prompt(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        ids = args[0] if args else kwargs["input_ids"]
        state["sign"] = torch.where(ids[:, 1] == eos_id, -1.0, 1.0)[:, None, None]

    def steer(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
        hidden = _hidden(output)
        # Without input ids (encode_from_embeddings) the rows are conditional.
        hidden = hidden + (state.pop("sign", 1.0) * shift).to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    # First, because transformers records hidden_states, which SDXL uses, with hooks of its own.
    steering = layer.register_forward_hook(steer, prepend=True)
    return encoder.register_forward_pre_hook(read_prompt, with_kwargs=True), steering


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Train or load the k-SAE, build the concept's steering feature and attach the hook."""
    t0 = time.perf_counter()
    remove_steering_hooks(backbone)
    concept = ", ".join(spec.erase)  # upstream's concept is one comma-separated prompt
    concept_acts = collect_activations(backbone, [concept], hp.layer, hp.layer_2)[0]

    metrics: dict[str, float] = {}
    if hp.sae_checkpoint_path is not None:
        sae = load_sae(hp.sae_checkpoint_path, concept_acts.shape[1]).to(backbone.device)
    elif hp.train_prompts:
        prompts = (
            [item.prompt for item in load_prompt_csv(hp.train_prompts)[0]]
            if isinstance(hp.train_prompts, str)
            else hp.train_prompts
        )
        acts = collect_activations(backbone, prompts, hp.layer, hp.layer_2).flatten(0, 1)
        logger.info("Training the k-SAE on %d tokens of %d prompts", len(acts), len(prompts))
        sae, metrics = train_sae(acts, hp, logger)
    else:
        raise ValueError("Concept Steerers needs sae_checkpoint_path, or train_prompts to train the k-SAE on")

    with torch.no_grad():
        feature = sae.encode_without_topk(concept_acts) @ sae.decoder.weight.T  # [L, d_model]
    cfg = {"concept": concept, "layer": hp.layer, "strength": hp.strength}
    if backbone.family == "sdxl_unet":
        cfg["layer_2"] = hp.layer_2
    tensors = {"steering_feature": feature, **{f"sae.{k}": v for k, v in sae.state_dict().items()}}
    attach(backbone, cfg, tensors)
    return {
        "edited": [],
        "hook_config": cfg,
        "hook_tensors": tensors,
        "metrics": {
            **metrics,
            "steering_feature_norm": feature.norm(dim=1).mean().item(),
            "wall_s": time.perf_counter() - t0,
        },
    }
