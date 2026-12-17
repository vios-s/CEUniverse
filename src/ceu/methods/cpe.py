# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPE (Concept Pinpoint Eraser via Residual Attention Gate).

Clean-room reimplementation of CPE (Lee et al.; upstream ``Hyun1A/CPE`` &
``erase-eval/train_methods/train_cpe.py`` & ``utils_cpe.py``) without
``xformers``, ``bitsandbytes``, deprecated ``torch.svd``, or relative CSV paths.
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
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ceu.backbones.base import Backbone
from ceu.methods.eap import build_candidate_pool
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": True,
    "anchor": True,
}


class HParams(BaseModel):
    """Defaults of the authors' artist configuration (``Hyun1A/CPE``: configs/train_artist and its shell script)."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(default=1, ge=1)
    alpha: float = Field(default=1.0, ge=0.0)
    gate_rank: int = Field(default=16, ge=1)
    n_head: int = Field(default=1, ge=1)
    num_stages: int = Field(default=10, ge=1)
    iterations: int = Field(default=450, ge=1)
    factor_init_iter: int = Field(default=4, ge=1)
    lr: float = Field(default=3e-5, gt=0.0)
    factor_init_lr: float = Field(default=10.0, gt=0.0)
    lr_scheduler_num_cycles: int = Field(default=1, ge=1)
    factor_init_lr_cycle: int = Field(default=2, ge=1)
    lr_warmup_steps: int = Field(default=5, ge=0)
    do_adv_learn: bool = True
    adv_iters: int = Field(default=450, ge=1)
    adv_lr: float = Field(default=1e-2, gt=0.0)
    num_add_prompts: int = Field(default=16, ge=1)
    adv_coef: float = Field(default=1.0, ge=0.0)
    pal: float = Field(default=1e4, ge=0.0)
    adv_lr_warmup_steps: int = Field(default=5, ge=0)
    guidance_scale: float = 0.5
    sampling_batch_size: int = Field(default=16, ge=1)
    noise_scale: float = Field(default=0.001, ge=0.0)
    mixup: bool = True
    max_grad_norm: float = Field(default=0.0, ge=0.0)
    max_anchor_pool: int = Field(default=512, ge=2)
    # One is drawn per step and filled with the concept and, for the target, with the anchor.
    prompt_templates: list[str] = Field(
        default=["{}", "a photo of {}", "a picture of {}", "an image of {}", "a painting of {}", "a drawing of {}"], min_length=1
    )

    @field_validator("prompt_templates")
    @classmethod
    def _check_templates(cls, v: list[str]) -> list[str]:
        if any("{}" not in t for t in v):
            raise ValueError("every prompt template needs a '{}'")
        return v


class AttentionGate(nn.Module):
    """Residual sigmoid attention gate producing ``(edit_direction, concept_one_hot)``."""

    def __init__(
        self,
        *,
        d_model: int,
        gate_rank: int = 16,
        n_head: int = 1,
        n_concepts: int = 1,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.gate_rank = int(gate_rank)
        self.n_head = max(1, min(int(n_head), int(gate_rank)))
        while self.gate_rank % self.n_head != 0:
            self.n_head -= 1
        self.n_concepts = int(n_concepts)
        self.temperature = float(temperature)

        self.w_qs = nn.Parameter(torch.empty(n_concepts, d_model, gate_rank))
        self.w_ks = nn.Parameter(torch.empty(n_concepts, d_model, gate_rank))
        self.scaler = nn.Parameter(torch.zeros(n_concepts, d_model, 1))
        nn.init.kaiming_uniform_(self.w_qs, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_ks, a=math.sqrt(5))
        with torch.no_grad():
            self.w_qs.div_(float(d_model**2))
            self.w_ks.div_(float(d_model**2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, seq_len, _d = x.shape
        d_k = self.gate_rank // self.n_head
        wq = torch.einsum("btd,ndh->bnth", x, self.w_qs)

        qh = wq.view(b, self.n_concepts, seq_len, self.n_head, d_k).transpose(2, 3)
        # The authors use w_qs for the keys too; w_ks only exists to match their checkpoints.
        kh = wq.view(b, self.n_concepts, seq_len, self.n_head, d_k).transpose(2, 3)

        attn_logits = torch.matmul(qh, kh.transpose(3, 4)).sum(dim=2)  # [B, N, L, L]
        attn = F.softmax(attn_logits, dim=-1)
        e_agg = torch.einsum("bnst,btd->bnsd", attn, x)  # [B, N, L, D]

        scale = torch.sigmoid(self.temperature * torch.einsum("ndi,bntd->bnti", self.scaler, e_agg))
        scale_max_val, scale_max_ind = scale.max(dim=1, keepdim=True)  # [B, 1, L, 1]
        idx_2d = scale_max_ind[:, 0, :, 0]  # [B, L]
        ind_one_hot = F.one_hot(idx_2d, num_classes=self.n_concepts).permute(0, 2, 1).unsqueeze(-1)
        edit_direction = (scale_max_val * ind_one_hot.to(e_agg.dtype) * e_agg).sum(dim=1)
        return edit_direction, ind_one_hot.to(e_agg.dtype)


class CPELayerResAG(nn.Module):
    """Per-concept gated rank-``r`` residual LoRA wrapper for ``attn2.{to_k, to_v}``."""

    def __init__(
        self,
        cpe_name: str,
        org_module: nn.Linear,
        attention_gate: AttentionGate,
        *,
        rank: int = 1,
        alpha: float = 1.0,
        n_concepts: int = 1,
    ) -> None:
        super().__init__()
        self.cpe_name = cpe_name
        # Wrap base linear in a tuple so nn.Module does not register or unfreeze it under network.parameters()
        self._org_ref: tuple[nn.Linear] = (org_module,)
        self.attention_gate = attention_gate
        self.rank = int(rank)
        eff_alpha = float(rank if alpha == 0 else alpha)
        self.scale = eff_alpha / float(rank)
        self.n_concepts = int(n_concepts)

        in_dim = org_module.in_features
        out_dim = org_module.out_features
        self.lora_down = nn.Parameter(torch.empty(n_concepts, in_dim, rank))
        self.lora_up = nn.Parameter(torch.zeros(n_concepts, rank, out_dim))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))

        self.enabled = True
        self._org_forward = org_module.forward

    def attach(self) -> None:
        self._org_ref[0].forward = self.forward

    def detach(self) -> None:
        self._org_ref[0].forward = self._org_forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self._org_forward(x.to(self._org_ref[0].weight.dtype))
        if not self.enabled:
            return base_out
        edit_direction, ind_one_hot = self.attention_gate(x.to(self.lora_down.dtype))
        sel_down = torch.einsum("ndh,bnti->btdh", self.lora_down, ind_one_hot)
        sel_up = torch.einsum("nhd,bnti->bthd", self.lora_up, ind_one_hot)
        down = torch.einsum("btd,btdh->bth", edit_direction, sel_down)
        up = torch.einsum("bth,bthd->btd", down, sel_up)
        return base_out + (up * self.scale).to(base_out.dtype)


class CPENetworkResAG(nn.Module):
    """Container holding AttentionGate + all ``Transformer2DModel`` ``attn2.{to_k, to_v}`` CPE layers."""

    def __init__(
        self,
        unet: nn.Module,
        *,
        rank: int = 1,
        alpha: float = 1.0,
        gate_rank: int = 16,
        n_head: int = 1,
        n_concepts: int = 1,
    ) -> None:
        super().__init__()
        d_model = int(getattr(unet.config, "cross_attention_dim", 768))
        self.attention_gate = AttentionGate(
            d_model=d_model,
            gate_rank=gate_rank,
            n_head=n_head,
            n_concepts=n_concepts,
        )
        self.layers = nn.ModuleList()
        self.layer_pairs: list[tuple[CPELayerResAG, CPELayerResAG]] = []
        self.lipschitz_k: list[torch.Tensor] = []
        self.lipschitz_v: list[torch.Tensor] = []

        for mod_name, mod in unet.named_modules():
            if mod.__class__.__name__ == "Transformer2DModel":
                for sub_name, sub_mod in mod.named_modules():
                    if sub_name.endswith("attn2") and hasattr(sub_mod, "to_k") and hasattr(sub_mod, "to_v"):
                        mat_o = sub_mod.to_out[0].weight.detach().float()
                        mat_q = sub_mod.to_q.weight.detach().float()
                        mat_v = sub_mod.to_v.weight.detach().float()
                        s_o = torch.linalg.svdvals(mat_o)[0]
                        s_q = torch.linalg.svdvals(mat_q)[0]
                        s_ov = torch.linalg.svdvals(mat_o @ mat_v)[0]
                        self.lipschitz_k.append(s_ov * s_q)
                        self.lipschitz_v.append(s_o)

                        prefix_k = f"lora_unet_{mod_name}_{sub_name}_to_k".replace(".", "_")
                        prefix_v = f"lora_unet_{mod_name}_{sub_name}_to_v".replace(".", "_")
                        lk = CPELayerResAG(
                            prefix_k,
                            sub_mod.to_k,
                            self.attention_gate,
                            rank=rank,
                            alpha=alpha,
                            n_concepts=n_concepts,
                        )
                        lv = CPELayerResAG(
                            prefix_v,
                            sub_mod.to_v,
                            self.attention_gate,
                            rank=rank,
                            alpha=alpha,
                            n_concepts=n_concepts,
                        )
                        self.layers.append(lk)
                        self.layers.append(lv)
                        self.layer_pairs.append((lk, lv))

        if not self.layers:
            raise RuntimeError("No Transformer2DModel attn2.{to_k, to_v} modules found for CPE.")

    def attach(self) -> None:
        for layer in self.layers:
            layer.attach()

    def detach(self) -> None:
        for layer in self.layers:
            layer.detach()

    @contextmanager
    def disabled(self) -> Iterator[None]:
        prev = [layer.enabled for layer in self.layers]
        for layer in self.layers:
            layer.enabled = False
        try:
            yield
        finally:
            for layer, p in zip(self.layers, prev):
                layer.enabled = p


class PromptTuningLayer(nn.Module):
    """Additive adversarial soft-prompt pool grown each CPE stage."""

    def __init__(self, num_add_prompts: int, seq_len: int, token_dim: int, device: torch.device) -> None:
        super().__init__()
        self.num_add_prompts = int(num_add_prompts)
        self.seq_len = int(seq_len)
        self.token_dim = int(token_dim)
        self.device_ref = device
        self.prompts: nn.Parameter | None = None
        self.prompts_prev: torch.Tensor | None = None

    def expand_prompts(self) -> None:
        if self.prompts is not None:
            cur_det = self.prompts.detach().clone()
            self.prompts_prev = (
                cur_det
                if self.prompts_prev is None
                else torch.cat([self.prompts_prev, cur_det], dim=0)
            )
        p = torch.empty(
            (self.num_add_prompts, self.seq_len, self.token_dim),
            device=self.device_ref,
            dtype=torch.float32,
        )
        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        with torch.no_grad():
            p.div_(float(self.token_dim**2))
        self.prompts = nn.Parameter(p)

    def forward_active(self, target_emb: torch.Tensor) -> torch.Tensor:
        if self.prompts is None:
            return torch.empty((0, *target_emb.shape[1:]), device=target_emb.device, dtype=target_emb.dtype)
        return target_emb + self.prompts

    def forward_eval(self, target_emb: torch.Tensor) -> torch.Tensor:
        if self.prompts is None:
            return torch.empty((0, *target_emb.shape[1:]), device=target_emb.device, dtype=target_emb.dtype)
        return target_emb + self.prompts.detach()


def sample_mixup_anchors(
    anchor_cache: torch.Tensor,
    sampling_batch_size: int,
    *,
    noise_scale: float = 0.0,
    mixup: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """MixUp Beta(1, 1) (Uniform[0, 1]) sampling over cached anchor text embeddings."""
    n = anchor_cache.shape[0]
    idx = torch.randint(0, n, (2 * sampling_batch_size,), generator=generator, device=anchor_cache.device)
    embs = anchor_cache[idx]
    if noise_scale > 0:
        norms = embs.reshape(embs.shape[0], -1).norm(p=2, dim=1, keepdim=True).unsqueeze(-1)
        noise = torch.randn(embs.shape, generator=generator, device=embs.device, dtype=embs.dtype)
        embs = embs + float(noise_scale) * norms * noise
    pairs = embs.view(sampling_batch_size, 2, *embs.shape[1:])
    if mixup:
        alpha = torch.rand((sampling_batch_size, 1, 1), generator=generator, device=embs.device, dtype=embs.dtype)
        return alpha * pairs[:, 0] + (1.0 - alpha) * pairs[:, 1]
    return pairs[:, 0]


def _cosine_restarts(step: int, warmup: int, total: int, cycles: int) -> float:
    if step < warmup:
        return float(step) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    if prog >= 1.0:
        return 0.0
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * ((float(cycles) * prog) % 1.0))))


def _train_one_concept(
    backbone: Backbone,
    network: CPENetworkResAG,
    hp: HParams,
    *,
    emb_erase: torch.Tensor,
    emb_neutral: torch.Tensor,
    emb_uncond: torch.Tensor,
    emb_anchor_cache: torch.Tensor,
    gen: torch.Generator,
) -> tuple[list[float], list[float]]:
    """Alternate erasing with learning soft prompts that bring the concept back. ``network`` holds one concept."""
    seq_len, token_dim = emb_neutral.shape[1], emb_neutral.shape[2]
    adv_prompts = PromptTuningLayer(hp.num_add_prompts, seq_len, token_dim, backbone.device)
    n_modules = max(1, 2 * len(network.layer_pairs))
    erase_losses: list[float] = []
    adv_losses: list[float] = []
    for stage in range(hp.num_stages):
        iters_s = hp.factor_init_iter * hp.iterations if stage == 0 else hp.iterations
        lr_s = hp.factor_init_lr * hp.lr if stage == 0 else hp.lr
        cycles_s = hp.factor_init_lr_cycle * hp.lr_scheduler_num_cycles if stage == 0 else hp.lr_scheduler_num_cycles

        network.requires_grad_(True)
        network.train()
        optimizer = torch.optim.AdamW(network.parameters(), lr=lr_s)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda st, w=hp.lr_warmup_steps, tot=iters_s, cyc=cycles_s: _cosine_restarts(st, w, tot, cyc)
        )

        for _ in range(iters_s):
            optimizer.zero_grad(set_to_none=True)
            k = int(torch.randint(0, len(emb_erase), (1,), generator=gen, device=backbone.device).item())
            emb_t = emb_erase[k : k + 1]
            emb_n = emb_neutral[k : k + 1]
            anchors_b = sample_mixup_anchors(
                emb_anchor_cache,
                hp.sampling_batch_size,
                noise_scale=hp.noise_scale,
                mixup=hp.mixup,
                generator=gen,
            )
            emb_adv = adv_prompts.forward_eval(emb_t)
            n_adv = emb_adv.shape[0]
            targets = torch.cat([emb_t, emb_adv], dim=0) if n_adv > 0 else emb_t
            batch_in = torch.cat([targets, emb_n, emb_uncond, anchors_b], dim=0).float()

            loss_ek = torch.tensor(0.0, device=backbone.device)
            loss_ev = torch.tensor(0.0, device=backbone.device)
            loss_ak = torch.tensor(0.0, device=backbone.device)
            loss_av = torch.tensor(0.0, device=backbone.device)
            loss_adv_k = torch.tensor(0.0, device=backbone.device)
            loss_adv_v = torch.tensor(0.0, device=backbone.device)

            for pair_idx, (lk, lv) in enumerate(network.layer_pairs):
                with torch.no_grad():
                    with network.disabled():
                        k_org = lk._org_ref[0](batch_in).float()
                        v_org = lv._org_ref[0](batch_in).float()
                k_stu = lk._org_ref[0](batch_in).float()
                v_stu = lv._org_ref[0](batch_in).float()

                for is_k, stu, org in ((True, k_stu, k_org), (False, v_stu, v_org)):
                    t_o = org[0:1]
                    n_o = org[1 + n_adv : 2 + n_adv]
                    c_o = org[2 + n_adv :]
                    t_s = stu[0:1]
                    c_s = stu[2 + n_adv :]

                    lip = (
                        (network.lipschitz_k[pair_idx].to(stu.device) / float(seq_len))
                        if is_k
                        else network.lipschitz_v[pair_idx].to(stu.device)
                    )
                    e_term = (lip * ((n_o - t_s) + hp.guidance_scale * (n_o - t_o)) ** 2).mean()
                    a_term = (lip * (c_o - c_s) ** 2).mean()
                    if is_k:
                        loss_ek = loss_ek + e_term
                        loss_ak = loss_ak + a_term
                    else:
                        loss_ev = loss_ev + e_term
                        loss_av = loss_av + a_term

                    if n_adv > 0:
                        adv_s = stu[1 : 1 + n_adv]
                        n_adv_o = n_o.repeat(n_adv, 1, 1)
                        adv_term = (lip * ((n_adv_o - adv_s) + hp.guidance_scale * (n_o - t_o)) ** 2).mean()
                        if is_k:
                            loss_adv_k = loss_adv_k + adv_term
                        else:
                            loss_adv_v = loss_adv_v + adv_term

            l_erase = (loss_ek + loss_ev) / float(n_modules)
            l_anchor = (loss_ak + loss_av) / float(n_modules)
            l_adv = (loss_adv_k + loss_adv_v) / float(n_modules)
            total = l_erase + hp.adv_coef * l_adv + hp.pal * l_anchor
            total.backward()
            if hp.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(network.parameters(), hp.max_grad_norm)
            optimizer.step()
            sched.step()
            erase_losses.append(float(total.detach().item()))

        if hp.do_adv_learn:
            adv_prompts.expand_prompts()
            network.requires_grad_(False)
            network.eval()
            assert adv_prompts.prompts is not None
            opt_adv = torch.optim.AdamW([adv_prompts.prompts], lr=hp.adv_lr)
            sched_adv = torch.optim.lr_scheduler.LambdaLR(
                opt_adv, lr_lambda=lambda st: _cosine_restarts(st, hp.adv_lr_warmup_steps, hp.adv_iters, 1)
            )
            for _ in range(hp.adv_iters):
                opt_adv.zero_grad(set_to_none=True)
                k = int(torch.randint(0, len(emb_erase), (1,), generator=gen, device=backbone.device).item())
                emb_t = emb_erase[k : k + 1]
                emb_adv = adv_prompts.forward_active(emb_t).float()
                loss_adv_step = torch.tensor(0.0, device=backbone.device)
                for pair_idx, (lk, lv) in enumerate(network.layer_pairs):
                    with torch.no_grad():
                        with network.disabled():
                            k_to = lk._org_ref[0](emb_t.float()).repeat(emb_adv.shape[0], 1, 1)
                            v_to = lv._org_ref[0](emb_t.float()).repeat(emb_adv.shape[0], 1, 1)
                    k_as = lk._org_ref[0](emb_adv)
                    v_as = lv._org_ref[0](emb_adv)
                    wk = network.lipschitz_k[pair_idx].to(emb_adv.device) / float(seq_len)
                    wv = network.lipschitz_v[pair_idx].to(emb_adv.device)
                    loss_adv_step = loss_adv_step + (wk * (k_as - k_to) ** 2).mean() + (wv * (v_as - v_to) ** 2).mean()
                loss_adv_step = loss_adv_step / float(n_modules)
                loss_adv_step.backward()
                opt_adv.step()
                sched_adv.step()
                adv_losses.append(float(loss_adv_step.detach().item()))
    return erase_losses, adv_losses


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Execute CPE multi-stage residual attention gate unlearning."""
    if not spec.erase:
        raise ValueError("CPE requires at least one concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)
    gen = torch.Generator(device=backbone.device).manual_seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    backbone.unet.eval()
    backbone.unet.requires_grad_(False)

    def new_network(n_concepts: int) -> CPENetworkResAG:
        return CPENetworkResAG(
            backbone.unet, rank=hp.rank, alpha=hp.alpha, gate_rank=hp.gate_rank, n_head=hp.n_head, n_concepts=n_concepts
        ).to(backbone.device)

    anchor_str = spec.single_anchor()
    pool = build_candidate_pool(
        backbone,
        preserve=spec.preserve,
        ignore_special_tokens=True,
        max_vocab_scan=hp.max_anchor_pool,
    )[: hp.max_anchor_pool]
    with torch.no_grad():
        emb_uncond = backbone.encode([""]).tokens
        emb_neutral = torch.cat([backbone.encode([t.replace("{}", anchor_str)]).tokens for t in hp.prompt_templates])
        emb_anchor_cache = torch.cat([backbone.encode([w]).tokens for w in pool], dim=0)

    logger.info(
        "CPE start | concepts=%s stages=%d iters=%d rank=%d gate_rank=%d anchors=%d",
        spec.erase, hp.num_stages, hp.iterations, hp.rank, hp.gate_rank, len(pool),
    )  # fmt: skip

    # Each concept gets its own gate and adapter, trained alone; they are stacked at the end.
    erase_losses: list[float] = []
    adv_losses: list[float] = []
    states: list[dict[str, torch.Tensor]] = []
    for concept in spec.erase:
        network = new_network(1)
        network.attach()
        try:
            with torch.no_grad():
                emb_erase = torch.cat([backbone.encode([t.replace("{}", concept)]).tokens for t in hp.prompt_templates])
            losses = _train_one_concept(
                backbone,
                network,
                hp,
                emb_erase=emb_erase,
                emb_neutral=emb_neutral,
                emb_uncond=emb_uncond,
                emb_anchor_cache=emb_anchor_cache,
                gen=gen,
            )
        finally:
            network.detach()
        erase_losses += losses[0]
        adv_losses += losses[1]
        states.append({k: v.detach() for k, v in network.state_dict().items()})

    network = new_network(len(spec.erase))
    network.load_state_dict({k: torch.cat([st[k] for st in states]) for k in states[0]}, strict=True)
    network.requires_grad_(False)
    network.attach()
    try:
        network.eval()
        # Keep CPE gated adapter active on backbone.unet; export complete gated weights cleanly
        lora_state = {
            k: v.detach().cpu().clone() for k, v in network.state_dict().items()
        }
        lora_config = {
            "method": "cpe",
            "rank": hp.rank,
            "alpha": float(hp.rank if hp.alpha == 0 else hp.alpha),
            "gate_rank": hp.gate_rank,
            "n_head": network.attention_gate.n_head,
            "n_concepts": len(spec.erase),
            "concepts": list(spec.erase),
            "target_layers": [layer.cpe_name for layer in network.layers],
        }
        # Persist reference to attached CPE network on backbone for post-run sampling convenience
        setattr(backbone, "_cpe_network", network)
    except Exception:
        network.detach()
        raise

    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, [])
    wall_s = time.perf_counter() - t0
    return {
        "edited": [],
        "lora_state_dict": lora_state,
        "lora_config": lora_config,
        "metrics": {
            "n_lora_tensors": len(lora_state),
            "n_cpe_layers": len(network.layers),
            "loss_initial": erase_losses[0],
            "loss_final": erase_losses[-1],
            "adv_loss_final": adv_losses[-1] if adv_losses else 0.0,
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
