# MIT License — Copyright (c) 2026 CEUniverse authors
"""AVCE: "No Concept Escapes the Audit: Auditing-Aware Unlearning for Verifiable Concept Erasure in Diffusion
Models" (Deng et al., arXiv:2610.05401).

Port of kaiyuan02415/AVCE @972689cdae3bedd96bf21b9c6b59dc7751758077 (MIT): ``avce/train_avce.py`` (Stage 1 "MUS"
closed-form cross-attention edit, Stage 2 "M2" fine-tuning with PAIA soft-prompt attacks, Hard Concept Mining,
dynamic loss weights, PCGrad and Beta timestep sampling) and the run-till-timestep loop of
``avce/utils/sdxl_utils.py``. Defaults are the authors' scripts ``avce/scripts/erase_{object,art,nudity}.sh``.

The released code differs from the paper's description (no K-probe anchor search, no self-attention shrinkage, no
retain loss; 100 not 500 iterations, lr 2e-5 not 1e-5, EMA 0.95 not 0.99). We follow the code.
Upstream is SDXL only; on SD 1.x the same algorithm runs on the backbone's own scheduler and latent size.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import random
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

from ceu.backbones.base import TextCond, unet_inputs
from ceu.methods.uce import last_subject_token
from ceu.ops.params import clone_frozen_unet, configure_trainable_params
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {"multi_erase": True, "preserve": False, "anchor": True}

TEMPLATES = {
    "art": ["painting by {c}", "art by {c}", "artwork by {c}", "picture by {c}", "style of {c}"],
    "object": ["image of {c}", "photo of {c}", "portrait of {c}", "picture of {c}", "painting of {c}"],
}
HCM_EMA_BETA, HCM_TAU, HCM_UNIFORM_MIX = 0.95, 0.7, 0.2
DLW_TAU, DLW_EPS = 0.7, 1e-3


class HParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_type: Literal["object", "art"] = "object"
    skip_mus: bool = False
    mus_method: Literal["tensor", "replace"] = "tensor"
    mus_erase_scale: float = 1.0
    mus_p: float = 2.0
    mus_alpha_min: float = 0.8
    mus_lamb: float = 0.5
    mus_entropy_samples: int = Field(default=20, ge=1)
    mus_entropy_bins: int = Field(default=20, ge=1)
    mus_noise_sigma: float = 0.01
    iterations: int = Field(default=100, ge=0)
    lr: float = Field(default=2e-5, gt=0.0)
    negative_guidance: float = 0.4
    guidance_scale: float = 2.0
    num_inference_steps: int = Field(default=50, ge=1)
    adv: bool = True
    adv_steps: int = Field(default=5, ge=1)
    adv_lr: float = 2e-4
    dts: bool = True
    concept_batch: int = Field(default=3, ge=1)


def mi_softmask(W: torch.Tensor, c: torch.Tensor, empty: torch.Tensor, p: float, noise_sigma: float,
                num_pos: int = 5, T: float = 0.7, eps: float = 1e-8) -> torch.Tensor:
    """``_compute_mi_softmask_emptyneg``, vectorised over output rows."""
    pos = c.repeat(num_pos, 1) + noise_sigma * torch.randn(num_pos, c.numel(), device=W.device, dtype=W.dtype)
    neg = empty.repeat(num_pos, 1) + noise_sigma * torch.randn(num_pos, c.numel(), device=W.device, dtype=W.dtype)
    labels = torch.cat([torch.ones(num_pos), torch.zeros(num_pos)]).bool().to(W.device)
    acts = W @ torch.cat([pos, neg]).t()
    z = acts > acts.median(dim=1, keepdim=True).values
    k = 2 * num_pos
    n = {(a, b): ((z == a) & (labels == b)).sum(1).to(W.dtype) + eps for a in (1, 0) for b in (1, 0)}
    p_ = {key: v / k for key, v in n.items()}
    row = {a: p_[(a, 1)] + p_[(a, 0)] for a in (1, 0)}
    col = {b: p_[(1, b)] + p_[(0, b)] for b in (1, 0)}
    mi = sum(p_[(a, b)] * torch.log(p_[(a, b)] / (row[a] * col[b])) for a in (1, 0) for b in (1, 0))
    return torch.sigmoid((mi - mi.mean()) / (mi.std() + eps) / T).pow(p).view(-1, 1)


def entropy_factor(W: torch.Tensor, vecs: list[torch.Tensor], num_samples: int, bins: int, noise_sigma: float,
                   eps: float = 1e-8) -> torch.Tensor:
    """``_compute_entropy_factor``: 1 - normalised histogram entropy of each row's activations, vectorised."""
    x = torch.stack([c + torch.randn_like(c) * noise_sigma for c in vecs for _ in range(num_samples)])
    acts = torch.nan_to_num(W @ x.t(), nan=0.0)
    lo, hi = acts.min(1, keepdim=True).values, acts.max(1, keepdim=True).values
    acts = ((acts - lo) / (hi - lo + eps)).float()
    idx = (acts * bins).long().clamp(0, bins - 1)  # torch.histc's binning on [0, 1]
    hist = torch.zeros(acts.shape[0], bins, device=W.device).scatter_add_(1, idx, torch.ones_like(acts))
    prob = hist / (hist.sum(1, keepdim=True) + eps)
    return (1 - (-(prob * (prob + eps).log()).sum(1)) / math.log(bins)).to(W.dtype)


def _attn2_layers(unet: torch.nn.Module) -> list[torch.nn.Module]:
    """Upstream's layer order (``named_modules``), which fixes the order of the random draws."""
    return [m for n, m in unet.named_modules() if "attn2" in n and type(m).__name__ == "Attention"]


@torch.no_grad()
def mus_edit(backbone: Any, concepts: list[str], hp: HParams) -> None:
    """Stage 1 ``mus_edit_stage`` (``svd=False`` as in every script), on ``backbone.unet`` in place."""
    old_texts = [t for c in concepts for t in [c, *(p.format(c=c) for p in TEMPLATES[hp.concept_type])]]
    cond = backbone.encode(old_texts + [" ", ""])
    toks, mask = cond.tokens.float(), cond.mask
    vecs = [last_subject_token(toks[i], mask[i])[0] for i in range(len(old_texts))]
    new_tok, f_n = toks[-2], int(mask[-2].sum()) - 2
    empty = toks[-1, 1]
    C = torch.stack(vecs, 1)
    CCt = C @ C.t()
    n_tok = toks.shape[1]
    for name in ("to_v", "to_k"):
        for ca in _attn2_layers(backbone.unet):
            proj = getattr(ca, name)
            W = proj.weight.detach().float()
            mat1 = hp.mus_lamb * W.clone()
            mat2 = hp.mus_lamb * torch.eye(W.shape[1], device=W.device) + CCt
            for i, c in enumerate(vecs):
                f_o = int(mask[i].sum()) - 2
                far = max(f_o, f_n)
                ctx = toks[i][f_o : n_tok - max(0, far - f_o)]
                v = new_tok[f_n : n_tok - max(0, far - f_n)] @ W.t()
                if hp.mus_method == "tensor":
                    u = ctx @ W.t()
                    u = u / u.norm()
                    v = v - (u * v).sum() * u
                row_w = mi_softmask(W, c, empty, hp.mus_p, hp.mus_noise_sigma)
                mat1 += hp.mus_erase_scale * (v.t() @ ctx) * row_w
                mat2 += hp.mus_erase_scale * (ctx.t() @ ctx)
            W_new = torch.nan_to_num(mat1 @ torch.inverse(mat2), nan=0.0, posinf=60000.0, neginf=-60000.0)
            e = entropy_factor(W, vecs, hp.mus_entropy_samples, hp.mus_entropy_bins, hp.mus_noise_sigma)
            alpha = torch.nan_to_num(hp.mus_alpha_min + (1 - hp.mus_alpha_min) * e, nan=1.0).view(-1, 1)
            proj.weight.data.copy_(torch.nan_to_num(alpha * W_new + (1 - alpha) * W, nan=0.0))


def pcgrad_merge(losses: list[torch.Tensor], params: list[torch.nn.Parameter], weights: list[float],
                 eps: float = 1e-12) -> list[torch.Tensor | None]:
    """Upstream ``pcgrad_merge``: project each task gradient off the others it conflicts with, then weighted mean."""
    task = [list(torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)) for L in losses]
    k = len(task)
    proj = []
    for i in range(k):
        gi = [g.clone() if g is not None else None for g in task[i]]
        for j in torch.randperm(k).tolist():
            if j == i:
                continue
            pairs = [(a, b) for a, b in zip(gi, task[j]) if a is not None and b is not None]
            dot = sum((a * b).sum() for a, b in pairs)
            denom = sum((b * b).sum() for _, b in pairs)
            if dot < 0:
                coeff = dot / (denom + eps)
                for n, b in enumerate(task[j]):
                    if gi[n] is not None and b is not None:
                        gi[n] -= coeff * b
        proj.append(gi)
    merged: list[torch.Tensor | None] = []
    for n in range(len(params)):
        valid = [(proj[i][n], weights[i]) for i in range(k) if proj[i][n] is not None]
        ws = sum(w for _, w in valid)
        if not valid:
            merged.append(None)
        elif ws <= 0:
            merged.append(sum(g for g, _ in valid) / len(valid))
        else:
            merged.append(sum(g * w for g, w in valid) / ws)
    return merged


def hard_concept_sample(concepts: list[str], k: int, ema: dict[str, float]) -> list[str]:
    """Hard Concept Mining: sample ``k`` concepts without replacement, favouring high EMA loss."""
    hard = np.array([(ema[c] + 1e-3) ** HCM_TAU for c in concepts], dtype=np.float64)
    p = (1.0 - HCM_UNIFORM_MIX) * hard / (hard.sum() + 1e-12) + HCM_UNIFORM_MIX / len(concepts)
    k = min(k, len(concepts))
    p = np.clip(p, 0.0, None)
    if p.sum() <= 0:
        return random.sample(concepts, k=k)
    return [concepts[i] for i in np.random.choice(len(concepts), size=k, replace=False, p=p / p.sum()).tolist()]


def paia_attack(teacher: torch.nn.Module, student: torch.nn.Module, cond: TextCond, timesteps: torch.Tensor,
                shape: tuple[int, ...], steps: int, lr: float) -> torch.Tensor:
    """``run_paia_attack``. Like upstream, the attack's backward also adds gradients to the student's trainable
    weights, and they stay in ``.grad`` for the defence step."""
    adv = cond.tokens.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([adv], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        # randint(400, 800) is always past the end of a 50-step schedule, so upstream always uses its last timestep.
        t = timesteps[min(torch.randint(400, 800, (1,)).item(), len(timesteps) - 1)].reshape(1)
        lat = torch.randn(shape, dtype=adv.dtype).to(adv.device)
        c = dataclasses.replace(cond, tokens=adv)
        with torch.no_grad():
            base = teacher(lat, t, **unet_inputs(c)).sample
        F.mse_loss(student(lat, t, **unet_inputs(c)).sample, base).backward()
        opt.step()
    return adv.detach()


def run(backbone: Any, spec: RunSpec, hp: HParams, log: logging.Logger) -> dict[str, Any]:
    concepts = list(spec.erase)
    erase_from = spec.single_anchor()
    is_multi = len(concepts) > 1
    orig_dtype = backbone.unet.dtype
    backbone.unet.to(dtype=torch.float32)  # upstream trains in bfloat16; see configure_trainable_params
    teacher = clone_frozen_unet(backbone)
    if not hp.skip_mus:
        mus_edit(backbone, concepts, hp)
        log.info("AVCE stage 1 (MUS) edited %d cross-attention layers", len(_attn2_layers(backbone.unet)))

    names, params = configure_trainable_params(backbone, "text_kv")  # upstream esd-x-strict: attn2 to_k / to_v
    student = backbone.unet
    with torch.no_grad():
        cond = backbone.encode(concepts + [erase_from or "", ""])
        cond = cond.map(lambda x: x.float() if x.is_floating_point() else x)
    bank = {c: cond.map(lambda x, i=i: x[i : i + 1]) for i, c in enumerate(concepts)}
    from_c = cond.map(lambda x: x[-2:-1]) if erase_from else None  # upstream --erase_from; default: the concept
    null = cond.map(lambda x: x[-1:])
    if getattr(backbone, "_zero_empty_prompt", False):  # SDXL's pipeline uses zeros as the empty prompt
        null = dataclasses.replace(null, tokens=torch.zeros_like(null.tokens), pooled=torch.zeros_like(null.pooled))

    sched_cls = type(backbone.scheduler)  # the pipeline's own scheduler, as upstream's pipe() call
    shape = (1, int(student.config.in_channels), int(student.config.sample_size), int(student.config.sample_size))
    optimizer = torch.optim.Adam(params, lr=hp.lr)
    ema = {c: 1.0 for c in concepts}
    n = hp.num_inference_steps
    losses_log: list[float] = []

    def pred(model: torch.nn.Module, x: torch.Tensor, t: torch.Tensor, c: TextCond) -> torch.Tensor:
        return model(x, t.reshape(1), **unet_inputs(c)).sample

    try:
        for it in range(hp.iterations):
            optimizer.zero_grad()
            run_index = int(np.random.beta(2, 2) * (n - 1)) if hp.dts else random.randint(0, n - 1)
            run_index = max(0, min(run_index, n - 1))
            sched = sched_cls.from_config(backbone.scheduler.config)
            # Upstream reads the timestep before the first pipe() call has set the 50-step schedule; we always use it.
            sched.set_timesteps(n, device=backbone.device)
            t = sched.timesteps[run_index]
            prompt = bank[random.choice(concepts) if is_multi else concepts[0]]
            with torch.no_grad():  # pipe(..., run_till_timestep=run_index) with the original UNet
                xt = torch.randn(shape).to(backbone.device) * sched.init_noise_sigma
                for ts in sched.timesteps[:run_index]:
                    x_in = sched.scale_model_input(torch.cat([xt] * 2), ts)
                    e_u, e_c = teacher(x_in, ts, **unet_inputs(null, prompt)).sample.chunk(2)
                    xt = sched.step(e_u + hp.guidance_scale * (e_c - e_u), ts, xt).prev_sample
            # Like upstream, xt goes into the UNet without scale_model_input (matters only for Euler, i.e. SDXL).

            if hp.adv and it % 2 == 0:
                c = bank[random.choice(concepts)]
                adv = paia_attack(teacher, student, c, sched.timesteps, shape, hp.adv_steps, hp.adv_lr)
                with torch.no_grad():
                    target = pred(teacher, xt, t, null)
                loss = F.mse_loss(pred(student, xt, t, dataclasses.replace(c, tokens=adv)), target)
                loss.backward()
                optimizer.step()
                losses_log.append(float(loss.item()))
                continue

            batch = hard_concept_sample(concepts, hp.concept_batch, ema) if is_multi else concepts
            with torch.no_grad():
                null_pred = pred(teacher, xt, t, null)
            losses = []
            for c in batch:
                with torch.no_grad():
                    pos = pred(teacher, xt, t, bank[c])
                    src = pred(teacher, xt, t, from_c) if from_c is not None else pos
                l_esd = F.mse_loss(pred(student, xt, t, bank[c]), src - hp.negative_guidance * (pos - null_pred))
                losses.append(l_esd)
                ema[c] = HCM_EMA_BETA * ema[c] + (1.0 - HCM_EMA_BETA) * l_esd.item()
            if len(losses) == 1:
                losses[0].backward()
            else:
                ws = np.array([(ema[c] + DLW_EPS) ** DLW_TAU for c in batch], dtype=np.float64)
                ws = np.clip(ws / (float(ws.mean()) + 1e-12), 0.5, 2.0).tolist()
                for p, g in zip(params, pcgrad_merge(losses, params, ws)):
                    p.grad = g
            optimizer.step()
            losses_log.append(float(np.mean([x.item() for x in losses])))
    finally:
        student.eval()
        student.requires_grad_(False)
        del teacher
    student.to(dtype=orig_dtype)
    log.info("AVCE stage 2: %d iterations, last loss %.6f", hp.iterations, losses_log[-1] if losses_log else 0.0)
    return {
        "edited": names,
        "metrics": {
            "n_concepts": len(concepts),
            "n_steps": hp.iterations,
            "loss_first": round(losses_log[0], 8) if losses_log else 0.0,
            "loss_last": round(losses_log[-1], 8) if losses_log else 0.0,
        },
    }
