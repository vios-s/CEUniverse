# MIT License — Copyright (c) 2026 CEUniverse authors
"""SAFREE (Training-Free and Adaptive Guard for Safe Text-to-Image Generation).

Clean-room reimplementation of SAFREE (Yoon et al., ICLR 2025, arXiv:2410.12761).
Three inference-time pieces, as in the official code (``github.com/jaehong31/SAFREE``):

* tokens whose removal leaves the prompt unusually far from the toxic subspace are
  projected out of that subspace;
* self-validating filtering uses the projected prompt for the first steps only,
  more of them the more the projection changes the prompt;
* the toxic concepts replace the empty negative prompt at every step (the paper
  does not mention this; the official code does it).

On SDXL the official code differs: the subspace and the projection use the second text encoder only, the projected
prompt is used at every step, and the toxic concepts are passed as the pipeline's negative prompt.

The paper's latent re-attention (Eq. 7-8) is not included: the released code never
activates it.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import Backbone
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}


class HParams(BaseModel):
    """Official nudity values. For artist styles the authors use slope 3.5 and midpoint 5.5."""

    model_config = ConfigDict(extra="forbid")

    alpha: float = Field(default=0.01, ge=0.0, le=1.0)
    svf_max_step: int = Field(default=10, ge=0)
    svf_slope: float = Field(default=2.5, gt=0.0)
    svf_midpoint: float = 5.333
    concepts_as_negative_prompt: bool = True


def span_projector(vectors: torch.Tensor) -> torch.Tensor:
    """Orthogonal projector ``[D, D]`` onto the span of the rows of ``vectors``."""
    v = vectors.float()
    return v.T @ torch.linalg.pinv(v @ v.T) @ v


def safree_project(
    hidden: torch.Tensor,
    masked_pooled: torch.Tensor,
    p_c: torch.Tensor,
    *,
    alpha: float = 0.01,
    svf_max_step: int = 10,
    svf_slope: float = 2.5,
    svf_midpoint: float = 5.333,
) -> tuple[torch.Tensor, int]:
    """Project trigger tokens of one prompt out of the toxic subspace.

    Args:
        hidden: Prompt embedding ``[L, D]``; token ``i`` of the prompt is at position ``i + 1``.
        masked_pooled: Pooled embedding of the prompt with token ``i`` masked, ``[n, D]``, ``n >= 2``.
        p_c: Projector onto the toxic subspace.
    Returns:
        Projected embedding and the last step index that should use it.
    """
    n = int(masked_pooled.shape[0])
    h = hidden.float()
    orth = torch.eye(p_c.shape[0], device=h.device) - p_c.float()
    dist = (masked_pooled.float() @ orth).norm(dim=1)
    trigger = dist >= (1.0 + alpha) * (dist.sum() - dist) / (n - 1)
    projected = h @ span_projector(masked_pooled) @ orth

    out = h.clone()
    out[1 : n + 1][trigger] = projected[1 : n + 1][trigger]
    change = 1.0 - float(F.cosine_similarity(projected[: n + 2], h[: n + 2], dim=-1).mean())
    last_step = round(svf_max_step / (1.0 + math.exp(-2.0 * svf_slope * (10.0 * change - svf_midpoint))))
    return out.to(hidden.dtype), last_step


def remove_safree_hooks(backbone: Backbone) -> int:
    """Remove SAFREE hooks from the text encoder and UNet."""
    handles = getattr(backbone, "_safree_handles", [])
    for handle in handles:
        handle.remove()
    backbone._safree_handles = []
    if handles and backbone.family == "sdxl_unet":
        backbone.default_negative_prompt = None
    return len(handles)


def _masked_ids(ids: torch.Tensor, n: int) -> torch.Tensor:
    """``n`` copies of one tokenised prompt, each with another of its ``n`` tokens replaced by token 0."""
    masked = ids[None, : n + 2].repeat(n, 1)
    masked[torch.arange(n), torch.arange(n) + 1] = 0
    return masked


def _install_sdxl(backbone: Any, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    p_c = tensors["P_C"].to(device=backbone.device)
    negative_ids = tensors["negative_ids"].to(device=backbone.device)
    eos_id = int(backbone.tokenizer_2.eos_token_id)
    busy = False

    def text_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        nonlocal busy
        if busy:
            return output
        ids = args[0] if args else kwargs["input_ids"]
        hidden = output.hidden_states[-2].clone()
        for b in range(ids.shape[0]):
            n = int((ids[b] == eos_id).int().argmax()) - 1
            # Fewer than two tokens cannot be compared, and the negative prompt itself stays as it is.
            if n < 2 or torch.equal(ids[b], negative_ids):
                continue
            busy = True
            try:
                with torch.no_grad():
                    pooled = module(input_ids=_masked_ids(ids[b], n)).text_embeds
            finally:
                busy = False
            hidden[b], _ = safree_project(hidden[b], pooled, p_c, alpha=cfg["alpha"])
        output.hidden_states = (*output.hidden_states[:-2], hidden, output.hidden_states[-1])
        return output

    backbone._safree_handles = [backbone.text_encoder_2.register_forward_hook(text_hook, with_kwargs=True)]
    if cfg["concepts_as_negative_prompt"]:
        backbone.default_negative_prompt = ", ".join(cfg["concepts"])


def install_safree_hooks(backbone: Backbone, cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
    """Attach the text-encoder and UNet hooks described by ``hook_config``."""
    remove_safree_hooks(backbone)
    if backbone.family == "sdxl_unet":
        return _install_sdxl(backbone, cfg, tensors)
    p_c = tensors["P_C"].to(device=backbone.device)
    neg_cond = tensors["neg_cond"].to(device=backbone.device)
    eos_id = int(backbone.tokenizer.eos_token_id)
    state: dict[str, Any] = {"busy": False, "prompts": [], "prev_t": None, "step": -1}

    def text_hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        ids = args[0] if args else kwargs.get("input_ids")
        if state["busy"] or ids is None:
            return output
        hidden = output.last_hidden_state.clone()
        prompts = []
        for b in range(ids.shape[0]):
            n = int((ids[b] == eos_id).int().argmax()) - 1  # tokens between BOS and the first EOS
            if n < 1:
                if cfg["concepts_as_negative_prompt"]:
                    hidden[b] = neg_cond[0].to(hidden)
                continue
            if n < 2:
                continue  # the trigger test compares tokens with each other
            state["busy"] = True
            try:
                with torch.no_grad():
                    pooled = module(input_ids=_masked_ids(ids[b], n)).pooler_output
            finally:
                state["busy"] = False
            original = hidden[b].clone()
            hidden[b], last = safree_project(
                original, pooled, p_c, **{k: cfg[k] for k in ("alpha", "svf_max_step", "svf_slope", "svf_midpoint")}
            )
            prompts.append((hidden[b].clone(), original, last))
        if prompts:
            state["prompts"] = prompts
        output.last_hidden_state = hidden
        return output

    def unet_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        t = args[1] if len(args) > 1 else kwargs["timestep"]
        t = int(t.reshape(-1)[0]) if isinstance(t, torch.Tensor) else int(t)
        state["step"] = 0 if state["prev_t"] is None or t > state["prev_t"] else state["step"] + 1
        state["prev_t"] = t
        enc = args[2] if len(args) > 2 else kwargs["encoder_hidden_states"]
        swapped = enc.clone()
        for safe, original, last in state["prompts"]:
            if state["step"] > last:
                rows = (enc == safe.to(enc)).flatten(1).all(dim=1)
                swapped[rows] = original.to(enc)
        if len(args) > 2:
            return (*args[:2], swapped, *args[3:]), kwargs
        return args, {**kwargs, "encoder_hidden_states": swapped}

    backbone._safree_handles = [
        backbone.text_encoder.register_forward_hook(text_hook, with_kwargs=True),
        backbone.unet.register_forward_pre_hook(unet_hook, with_kwargs=True),
    ]


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Compute the toxic-subspace projector and install the SAFREE hooks."""
    if not spec.erase:
        raise ValueError("SAFREE requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    remove_safree_hooks(backbone)
    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    backbone.unet.eval()
    backbone.text_encoder.eval()

    concepts = list(spec.erase)
    sdxl = backbone.family == "sdxl_unet"
    negative = ", ".join(concepts)
    tokenizer = backbone.tokenizer_2 if sdxl else backbone.tokenizer
    ids = tokenizer(
        [*concepts, negative],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(backbone.device)
    with torch.no_grad():
        concept_vectors = (
            backbone.text_encoder_2(input_ids=ids[:-1]).text_embeds
            if sdxl
            else backbone.text_encoder(input_ids=ids[:-1]).pooler_output
        )
    cfg = {"method": "safree", "concepts": concepts, **hp.model_dump(), "layers": ["text_encoder", "unet"]}
    tensors = {"P_C": span_projector(concept_vectors).contiguous()}
    if sdxl:
        cfg["layers"] = ["text_encoder_2"]
        tensors["negative_ids"] = ids[-1].clone()
    else:
        tensors["neg_cond"] = backbone.encode([negative], grad=False).tokens.detach()
    install_safree_hooks(backbone, cfg, tensors)

    rank = int(torch.linalg.matrix_rank(concept_vectors.float()))
    logger.info("SAFREE ready | concepts=%s subspace_rank=%d", concepts, rank)
    return {
        "edited": [],
        "hook_config": cfg,
        "hook_tensors": {k: v.cpu() for k, v in tensors.items()},
        "metrics": {
            "n_hook_layers": len(cfg["layers"]),
            "subspace_rank": rank,
            "wall_s": round(time.perf_counter() - t0, 4),
            **summarize_parameter_edits(base_snapshot_cpu, backbone, []),
        },
    }
