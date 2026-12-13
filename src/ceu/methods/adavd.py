# MIT License — Copyright (c) 2026 CEUniverse authors
"""AdaVD (Precise, Fast, and Low-cost Concept Erasure in Value Space: Orthogonal Complement Matters).

Clean-room reimplementation of AdaVD (Wang et al., CVPR 2025; upstream
``erase-eval/train_methods/train_adavd.py``) as an ``inference_hook`` method
without hardcoded SD1.4 shapes (``77``, ``16``, ``640``) or global state.
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DPMSolverMultistepScheduler
from pydantic import BaseModel, Field

from ceu.backbones.base import Backbone, TextCond
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import RunSpec

CAPS: dict[str, bool] = {
    "multi_erase": True,
    "preserve": False,
    "anchor": False,
}


class HParams(BaseModel):
    """Hyperparameters matching AdaVD (``train_adavd.py`` & ``utils.py``)."""

    atten_type: Literal["retain", "erase", "original"] = "retain"
    record_type: Literal["values", "keys", "queries"] = "values"
    sigmoid_a: float = 100.0
    sigmoid_b: float = 0.93
    sigmoid_c: float = 2.0
    use_sigmoid: bool = True
    decomp_timestep: int = Field(default=0, ge=0)
    total_timesteps: int = Field(default=30, ge=1)
    guidance_scale: float = 7.5
    resolution: int | None = Field(default=None, ge=8)


def get_spread_embedding(tokens: torch.Tensor, eot_index: int) -> torch.Tensor:
    """Broadcast the final content token embedding across positions ``1..seq_len-1``."""
    spread = tokens.clone()
    src_idx = max(0, min(int(eot_index) - 1, tokens.shape[1] - 1))
    if tokens.shape[1] > 1:
        spread[:, 1:, :] = tokens[:, src_idx : src_idx + 1, :]
    return spread


def _extract_eot_idx(backbone: Backbone, prompt: str, tc: TextCond) -> int:
    if tc.eot_index is not None:
        return int(tc.eot_index[0].item())
    eos_id = getattr(backbone.tokenizer, "eos_token_id", None)
    max_len = int(getattr(backbone.tokenizer, "model_max_length", tc.tokens.shape[1]))
    ids = backbone.tokenizer(
        [prompt],
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
    ).input_ids[0]
    if eos_id is not None:
        matches = (ids == int(eos_id)).nonzero(as_tuple=True)[0]
        if matches.numel() > 0:
            return int(matches[0].item())
    return tc.tokens.shape[1] - 1


def gram_schmidt_matrix(vecs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute projection coefficients ``[N, N]`` and orthogonal basis ``[N, D]`` for row vectors."""
    n = vecs.shape[0]
    proj = torch.eye(n, device=vecs.device, dtype=vecs.dtype)
    basis = vecs.clone()
    for i in range(1, n):
        vi = vecs[i]
        row = proj[i].clone()
        acc = torch.zeros_like(vi)
        for j in range(i):
            qj = basis[j]
            denom = torch.dot(qj, qj).clamp_min(1e-12)
            coeff = -torch.dot(qj, vi) / denom
            row[j] = coeff
            acc = acc + coeff * qj
        proj[i] = row
        basis[i] = vi + acc
    # Recompute exact linear-combination matrix B = proj @ vecs for normalized orthogonal basis
    # When vecs already span independent concepts, recompute M so basis = M @ vecs directly:
    basis_out: list[torch.Tensor] = []
    proj_m = torch.eye(n, device=vecs.device, dtype=vecs.dtype)
    for i in range(n):
        vi = vecs[i]
        for j in range(i):
            qj = vecs[j]
            denom = torch.dot(qj, qj).clamp_min(1e-12)
            proj_m[i, j] = -torch.dot(qj, vi) / denom
    basis_out_tensor = proj_m @ vecs
    return proj_m, basis_out_tensor


def compute_orthogonal_complement(
    target_branch: torch.Tensor,  # [N, H, L, Dh]
    current_sample: torch.Tensor,  # [H, L, Dh]
    *,
    sigmoid_setting: tuple[float, float, float] | None = (100.0, 0.93, 2.0),
    project_matrix: torch.Tensor | None = None,  # [L, N, N]
    ortho_basis: torch.Tensor | None = None,  # [L, N, H*Dh]
) -> torch.Tensor:
    """Compute value/key projection component ``era_record`` shaped ``[H, L, Dh]`` to subtract/keep."""
    n_concepts, heads, seq_len, head_dim = target_branch.shape
    cur_flat = current_sample.permute(1, 0, 2).reshape(seq_len, heads * head_dim)  # [L, D]

    def _sigmoid(x: torch.Tensor) -> torch.Tensor:
        if sigmoid_setting is None:
            return x
        a, b, c = sigmoid_setting
        return float(c) / (1.0 + torch.exp(-float(a) * (x - float(b))))

    if n_concepts == 1 or ortho_basis is None or project_matrix is None:
        tar_flat = target_branch[0].permute(1, 0, 2).reshape(seq_len, heads * head_dim)  # [L, D]
        dot1 = (tar_flat * cur_flat).sum(dim=-1)
        dot2 = (tar_flat * tar_flat).sum(dim=-1)
        cos_sim = F.cosine_similarity(tar_flat, cur_flat, dim=-1)
        if sigmoid_setting is not None:
            cos_sim = _sigmoid(cos_sim)
        weight = torch.nan_to_num(cos_sim * (dot1 / dot2.clamp_min(1e-12)), nan=0.0)
        weight[0] = 0.0
        era_flat = weight.unsqueeze(-1) * tar_flat
        return era_flat.view(seq_len, heads, head_dim).permute(1, 0, 2)

    # Multi-concept Gram-Schmidt subspace decomposition
    tar_seq = target_branch.permute(2, 0, 1, 3).reshape(seq_len, n_concepts, heads * head_dim)  # [L, N, D]
    cur_seq = cur_flat.unsqueeze(1)  # [L, 1, D]
    dot1 = (ortho_basis * cur_seq).sum(dim=-1)  # [L, N]
    dot2 = (ortho_basis * ortho_basis).sum(dim=-1).clamp_min(1e-12)  # [L, N]
    weight = torch.nan_to_num(dot1 / dot2, nan=0.0).unsqueeze(1)  # [L, 1, N]
    weight[0] = 0.0
    cos_sim = F.cosine_similarity(tar_seq, cur_seq, dim=-1)  # [L, N]
    if sigmoid_setting is not None:
        cos_sim = _sigmoid(cos_sim)
    projected_basis = torch.bmm(project_matrix, cos_sim.unsqueeze(-1) * tar_seq)  # [L, N, D]
    era_flat = torch.bmm(weight, projected_basis).squeeze(1)  # [L, D]
    return era_flat.view(seq_len, heads, head_dim).permute(1, 0, 2)


class AdaVDAttnProcessor:
    """Runtime / recording cross-attention processor for AdaVD orthogonal value subtraction."""

    def __init__(
        self,
        module_name: str,
        *,
        atten_type: Literal["retain", "erase", "original"] = "retain",
        record: bool = False,
        record_type: Literal["values", "keys", "queries"] = "values",
        n_concepts: int = 1,
        sigmoid_setting: tuple[float, float, float] | None = (100.0, 0.93, 2.0),
        decomp_timestep: int = 0,
        target_data: dict[str, torch.Tensor] | None = None,
        recorded_store: dict[str, dict[str, torch.Tensor]] | None = None,
    ) -> None:
        self.module_name = module_name
        self.atten_type = atten_type
        self.record = record
        self.record_type = record_type
        self.n_concepts = n_concepts
        self.sigmoid_setting = sigmoid_setting
        self.decomp_timestep = decomp_timestep
        self.target_data = target_data or {}
        self.recorded_store = recorded_store
        self.current_timestep: int | None = None

    def _decompose_batch(self, current: torch.Tensor, heads: int) -> torch.Tensor:
        """Apply orthogonal decomposition across batch items [B, H, L, Dh]."""
        if self.atten_type == "original" or "target" not in self.target_data:
            return current
        if self.current_timestep is not None and self.current_timestep <= self.decomp_timestep:
            return current

        target = self.target_data["target"].to(device=current.device, dtype=current.dtype)
        # target: [2, N, H, L, Dh] -> 0: uncond branch, 1: cond branch
        proj_mat = self.target_data.get("project_matrix")
        ortho_b = self.target_data.get("ortho_basis")
        if proj_mat is not None:
            proj_mat = proj_mat.to(device=current.device, dtype=current.dtype)
        if ortho_b is not None:
            ortho_b = ortho_b.to(device=current.device, dtype=current.dtype)

        bh, seq_len, dh = current.shape
        batch_size = bh // heads
        reshaped = current.view(batch_size, heads, seq_len, dh)
        out_samples: list[torch.Tensor] = []

        # Match upstream CFG layout when batch_size >= 2 and divisible by 2
        is_cfg_batch = batch_size >= 2 and batch_size % 2 == 0
        for b_idx in range(batch_size):
            branch_idx = 0 if (is_cfg_batch and b_idx < batch_size // 2) else 1
            sample_hld = reshaped[b_idx]
            era = compute_orthogonal_complement(
                target[branch_idx],
                sample_hld,
                sigmoid_setting=self.sigmoid_setting,
                project_matrix=proj_mat[branch_idx] if proj_mat is not None else None,
                ortho_basis=ortho_b[branch_idx] if ortho_b is not None else None,
            )
            mod = (sample_hld - era) if self.atten_type == "retain" else era
            out_samples.append(mod)

        return torch.stack(out_samples, dim=0).reshape(bh, seq_len, dh)

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        is_cross = encoder_hidden_states is not None
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        else:
            batch_size = hidden_states.shape[0]

        seq_len = hidden_states.shape[1] if not is_cross else encoder_hidden_states.shape[1]
        attention_mask = attn.prepare_attention_mask(attention_mask, seq_len, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        enc = encoder_hidden_states if is_cross else hidden_states
        if is_cross and attn.norm_cross:
            enc = attn.norm_encoder_hidden_states(enc)

        key = attn.to_k(enc)
        value = attn.to_v(enc)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        if is_cross and not self.record:
            if self.record_type == "queries":
                query = self._decompose_batch(query, attn.heads)
            elif self.record_type == "keys":
                key = self._decompose_batch(key, attn.heads)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)

        if is_cross:
            if self.record and self.recorded_store is not None:
                tensor_map = {"queries": query, "keys": key, "values": value}
                picked = tensor_map[self.record_type].detach().cpu()
                # Expect batch = 2 * n_concepts ([uncond * N, spread_cond * N])
                h = attn.heads
                l_tok, d_h = picked.shape[1], picked.shape[2]
                reshaped = picked.view(2, self.n_concepts, h, l_tok, d_h)
                entry: dict[str, torch.Tensor] = {"target": reshaped}
                if self.n_concepts > 1:
                    proj_branches: list[torch.Tensor] = []
                    basis_branches: list[torch.Tensor] = []
                    for branch in range(2):
                        b_vals = reshaped[branch].permute(2, 0, 1, 3).reshape(l_tok, self.n_concepts, h * d_h)
                        pm_list: list[torch.Tensor] = []
                        ob_list: list[torch.Tensor] = []
                        for pos in range(l_tok):
                            pm, ob = gram_schmidt_matrix(b_vals[pos])
                            pm_list.append(pm)
                            ob_list.append(ob)
                        proj_branches.append(torch.stack(pm_list, dim=0))
                        basis_branches.append(torch.stack(ob_list, dim=0))
                    entry["project_matrix"] = torch.stack(proj_branches, dim=0)
                    entry["ortho_basis"] = torch.stack(basis_branches, dim=0)
                self.recorded_store[self.module_name] = entry
            elif not self.record and self.record_type == "values":
                value = self._decompose_batch(value, attn.heads)

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def install_adavd_processors(
    unet: nn.Module,
    *,
    atten_type: Literal["retain", "erase", "original"] = "retain",
    record: bool = False,
    record_type: Literal["values", "keys", "queries"] = "values",
    n_concepts: int = 1,
    sigmoid_setting: tuple[float, float, float] | None = (100.0, 0.93, 2.0),
    decomp_timestep: int = 0,
    target_records: dict[str, dict[str, torch.Tensor]] | None = None,
    recorded_store: dict[str, dict[str, torch.Tensor]] | None = None,
) -> list[str]:
    """Attach AdaVD processors to every UNet ``attn2`` module and return their names."""
    installed: list[str] = []
    for name, mod in unet.named_modules():
        if name.endswith("attn2") and hasattr(mod, "set_processor"):
            mod.set_processor(
                AdaVDAttnProcessor(
                    name,
                    atten_type=atten_type,
                    record=record,
                    record_type=record_type,
                    n_concepts=n_concepts,
                    sigmoid_setting=sigmoid_setting,
                    decomp_timestep=decomp_timestep,
                    target_data=(target_records or {}).get(name),
                    recorded_store=recorded_store,
                )
            )
            installed.append(name)
    if not installed:
        raise RuntimeError("No attn2 modules found on UNet for AdaVD.")
    return installed


def _latent_hw(backbone: Backbone, resolution: int | None) -> tuple[int, int]:
    if resolution is not None:
        s = resolution // 8
        return s, s
    s = int(getattr(backbone.unet.config, "sample_size", 64))
    return s, s


def run(backbone: Backbone, spec: RunSpec, hp: HParams, logger: logging.Logger) -> dict[str, Any]:
    """Record target cross-attention representations and install AdaVD inference hooks."""
    if not spec.erase:
        raise ValueError("AdaVD requires at least one erase concept in spec.erase.")

    t0 = time.perf_counter()
    torch.manual_seed(spec.seed)
    random.seed(spec.seed)

    base_snapshot_cpu = snapshot_parameters_cpu(backbone)
    backbone.unet.eval()

    with torch.no_grad():
        uncond_emb = backbone.encode([""]).tokens
        spread_list: list[torch.Tensor] = []
        for concept in spec.erase:
            tc = backbone.encode([concept])
            eot_idx = _extract_eot_idx(backbone, concept, tc)
            spread_list.append(get_spread_embedding(tc.tokens, eot_idx))
        target_spread = torch.cat(spread_list, dim=0)
        n_concepts = len(spec.erase)

        recorded_store: dict[str, dict[str, torch.Tensor]] = {}
        try:
            sched = DPMSolverMultistepScheduler.from_config(backbone.scheduler.config)
        except Exception:
            sched = backbone.scheduler
        sched.set_timesteps(hp.total_timesteps, device=backbone.device)
        first_t = sched.timesteps[0]

        lat_h, lat_w = _latent_hw(backbone, hp.resolution)
        in_channels = int(getattr(backbone.unet.config, "in_channels", 4))
        zero_latents = torch.zeros(
            (n_concepts, in_channels, lat_h, lat_w),
            device=backbone.device,
            dtype=backbone.dtype,
        )
        lat_in = torch.cat([zero_latents, zero_latents], dim=0)
        lat_in = sched.scale_model_input(lat_in, first_t)
        text_in = torch.cat([uncond_emb.repeat(n_concepts, 1, 1), target_spread], dim=0)

        install_adavd_processors(
            backbone.unet,
            atten_type="original",
            record=True,
            record_type=hp.record_type,
            n_concepts=n_concepts,
            recorded_store=recorded_store,
        )
        _ = backbone.unet(lat_in, first_t, encoder_hidden_states=text_in).sample

    sigmoid_cfg = (hp.sigmoid_a, hp.sigmoid_b, hp.sigmoid_c) if hp.use_sigmoid else None
    layer_names = install_adavd_processors(
        backbone.unet,
        atten_type=hp.atten_type,
        record=False,
        record_type=hp.record_type,
        n_concepts=n_concepts,
        sigmoid_setting=sigmoid_cfg,
        decomp_timestep=hp.decomp_timestep,
        target_records=recorded_store,
    )

    hook_tensors: dict[str, torch.Tensor] = {}
    for layer_name, tensors_dict in recorded_store.items():
        safe_prefix = layer_name.replace(".", "_")
        for tk, tv in tensors_dict.items():
            hook_tensors[f"{safe_prefix}__{tk}"] = tv

    edit_stats = summarize_parameter_edits(base_snapshot_cpu, backbone, [])
    wall_s = time.perf_counter() - t0
    logger.info(
        "AdaVD ready | concepts=%s layers=%d mode=%s record_type=%s",
        spec.erase,
        len(layer_names),
        hp.atten_type,
        hp.record_type,
    )

    return {
        "edited": [],
        "hook_config": {
            "method": "adavd",
            "atten_type": hp.atten_type,
            "record_type": hp.record_type,
            "n_concepts": n_concepts,
            "concepts": list(spec.erase),
            "sigmoid_setting": list(sigmoid_cfg) if sigmoid_cfg is not None else None,
            "decomp_timestep": hp.decomp_timestep,
            "layers": layer_names,
        },
        "hook_tensors": hook_tensors,
        "metrics": {
            "n_hook_layers": len(layer_names),
            "n_hook_tensors": len(hook_tensors),
            "n_concepts": n_concepts,
            "wall_s": round(wall_s, 4),
            **edit_stats,
        },
    }
