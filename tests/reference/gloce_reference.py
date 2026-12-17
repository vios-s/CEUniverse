# MIT License — Copyright (c) 2026 CEUniverse authors
"""The authors' GLoCE functions, retyped for CPU comparison with ``ceu.methods.gloce``.

Source: ``Hyun1A/GLoCE`` at c7615cc899f9ebae0635c226de40798c421fc864. Upstream states no licence; permission from the
authors is pending. Changes: only the ``unet_ca_out`` branch, no disk caches, no CUDA calls, no unused outputs, and
``register_sum_hook`` can also store the stacked tokens. Everything that computes a number is upstream's.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import LMSDiscreteScheduler


# src/engine/gloce_register_buffer.py: register_sum_buffer_avg_spatial
def register_sum_hook(buf: dict, st_timestep: int, end_timestep: int, keep: list | None = None):
    def forward_hook(module, input, output):
        t = buf["t"]
        if (t > st_timestep) and (t <= end_timestep):
            B, T, D = output.size()
            data = output[B // 2 :]
            width, height = int(data.size(1) ** 0.5), int(data.size(1) ** 0.5)
            avg_depth = 4
            data_spatial = [data.transpose(-1, -2).reshape(B // 2, D, width, height)]
            data_flatten = [data_spatial[-1].view(B // 2, D, -1).transpose(-1, -2)]
            b, t, d = data_flatten[-1].size()
            data_flatten[-1] = data_flatten[-1].reshape(b * t, -1)
            for _ in range(avg_depth - 1):
                data_spatial.append(F.avg_pool2d(data_spatial[-1], kernel_size=2, stride=2))
                data_flatten.append(data_spatial[-1].view(B // 2, D, -1).transpose(-1, -2))
                b, t, d = data_flatten[-1].size()
                data_flatten[-1] = data_flatten[-1].reshape(b * t, -1)
            data_flat = torch.cat(data_flatten, dim=0)
            if keep is not None:
                keep.append(data_flat)
            buf["n_sum_per_forward"] = data_flat.size(0)
            if buf["data"] is None:
                buf["data"] = data_flat.T @ data_flat
                buf["data_mean"] = data_flat.sum(dim=0, keepdim=True)
            else:
                buf["data"] += data_flat.T @ data_flat
                buf["data_mean"] += data_flat.sum(dim=0, keepdim=True)
            buf["n_forward"] += 1
        buf["t"] += 1

    return forward_hook


# src/engine/gloce_register_buffer.py: register_norm_buffer_avg_spatial
def register_norm_hook(buf: dict, st_timestep: int, end_timestep: int, Vh_rel: torch.Tensor, gate_mean: torch.Tensor):
    def forward_hook(module, input, output):
        t = buf["t"]
        if (t > st_timestep) and (t <= end_timestep):
            B, T, D = output.size()
            data = output[B // 2 :]
            data_flat = data.reshape((B // 2) * T, -1)
            diff_data = data_flat - gate_mean
            diff_data_norm = diff_data / diff_data.norm(dim=1, keepdim=True)
            data = ((Vh_rel @ diff_data_norm.T) ** 2).sum(dim=0, keepdim=True)
            val_max, ind_max = data.sum(dim=0).max(dim=0)
            buf["data_stack"].append(val_max.clone())
        buf["t"] += 1

    return forward_hook


# src/engine/train_util.py: embedding2img (without the image decoding)
@torch.no_grad()
def embedding2img(unet, embeddings, uncond_embeddings, seed, end_timestep, guidance_scale=7.5, ddim_steps=50):
    scheduler = LMSDiscreteScheduler(
        beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000
    )
    torch.manual_seed(seed)
    text_embeddings = torch.cat([uncond_embeddings, embeddings])
    size = unet.config.sample_size
    latents = torch.randn((1, unet.config.in_channels, size, size))
    scheduler.set_timesteps(ddim_steps)
    latents = latents * scheduler.init_noise_sigma
    for idx, t in enumerate(scheduler.timesteps):
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep=t)
        noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample
        if idx == end_timestep:
            break


def _get_registered_buffer(unet, modules, encode, prompts, make_hook, new_buf, n_generation, end_timestep):
    """src/engine/gloce_util.py: get_registered_buffer."""
    bufs = {n: new_buf() for n in modules}
    hooks = [m.register_forward_hook(make_hook(n, bufs[n])) for n, m in modules.items()]
    for prompt in prompts:
        for seed in range(n_generation):
            embedding2img(unet, encode([prompt]), encode([""]), seed, end_timestep)
            for n in modules:
                bufs[n]["t"] = 0
    for h in hooks:
        h.remove()
    return bufs


def _sum_buf():
    return {"t": 0, "data": None, "data_mean": None, "n_forward": 0, "n_sum_per_forward": 0}


# src/engine/gloce_util.py: prepare_text_embedding_token (anchor choice)
def select_anchor_words(encode, template, target, surround, n_anchor_concepts, n_avail_tokens=8):
    surround = [item.lower() for item in surround if target not in item.lower()]
    embeddings_target = encode([template.replace("{}", target)])
    embeddings_surround = encode([template.replace("{}", w) for w in surround])
    target_norm = embeddings_target / embeddings_target.norm(2, dim=-1, keepdim=True)
    surround_norm = embeddings_surround / embeddings_surround.norm(2, dim=-1, keepdim=True)
    similarity = torch.einsum(
        "ijk,njk->inj",
        target_norm[:, 1 : (1 + n_avail_tokens), :],
        surround_norm[:, 1 : (1 + n_avail_tokens), :],
    ).mean(dim=2)
    similarity = similarity.mean(dim=0)
    _, ind_sorted = similarity.sort()
    return [surround[i] for i in ind_sorted.tolist()[-n_anchor_concepts:]]


# update/update_gloce.py: train, for one target concept
@torch.no_grad()
def train(unet, modules, encode, target, mapping, update, anchors, *, gate_rank, update_rank, degen_rank, thresh,
          st_timestep, end_timestep, n_generation):
    def stats(prompt):
        bufs = _get_registered_buffer(
            unet, modules, encode, [prompt], lambda n, b: register_sum_hook(b, st_timestep, end_timestep), _sum_buf,
            n_generation, end_timestep,
        )
        out = {}
        for n, b in bufs.items():
            n_sum = b["n_forward"] * b["n_sum_per_forward"]
            mean = b["data_mean"] / n_sum
            out[n] = (mean, b["data"] / n_sum - mean.T @ mean)
        return out

    sur, tar, gate = stats(mapping), stats(target), stats(update)
    params, rel_gate = {}, {}
    for n in modules:
        surrogate_mean, surrogate_cov = sur[n]
        target_mean, target_cov = tar[n]
        gate_mean = gate[n][0]
        _, _, Vh_sur = torch.linalg.svd(surrogate_cov, full_matrices=False)
        _, _, Vh_tar = torch.linalg.svd(target_cov, full_matrices=False)
        Vh_upd = Vh_tar[:update_rank]
        dim_emb = Vh_upd.size(1)
        rel_mean = target_mean - gate_mean
        rel_cov = target_cov + rel_mean.T @ rel_mean
        _, _, Vh_gate = torch.linalg.svd(rel_cov, full_matrices=False)
        rel_gate[n] = Vh_gate[:gate_rank]
        params[n] = {
            "lora_degen": Vh_sur[:degen_rank].T,
            "bias": surrogate_mean.unsqueeze(0),
            "lora_update": (Vh_sur[:degen_rank] @ (torch.eye(dim_emb) - Vh_upd.T @ Vh_upd)).T,
            "debias": target_mean.squeeze(0).unsqueeze(0).unsqueeze(0),
            "select_weight": rel_gate[n].T.unsqueeze(0),
            "select_mean_diff": gate_mean,
        }
    norm = _get_registered_buffer(
        unet, modules, encode, anchors,
        lambda n, b: register_norm_hook(b, st_timestep, end_timestep, rel_gate[n], gate[n][0]),
        lambda: {"t": 0, "data_stack": []}, n_generation, end_timestep,
    )
    for n in modules:
        stack = torch.cat([imp.unsqueeze(0) for imp in norm[n]["data_stack"]], dim=0)
        tol1 = thresh
        x_center = stack.mean() + tol1 * stack.std()
        tol2 = 0.001 * tol1
        c_right = torch.tensor([0.99])
        C_right = torch.log(1 / (1 / c_right - 1))
        params[n]["imp_center"] = x_center
        params[n]["imp_slope"] = C_right / tol2
    return params


# src/models/gloce.py: SimpleSelectorOutProp + GLoCELayerOutProp, with generate_by_gloce.py's loading of N checkpoints
class GLoCELayerOutProp(nn.Module):
    def __init__(self, org_module, checkpoints, eta, st_step):
        super().__init__()
        self.lora_update = torch.stack([c["lora_update"] for c in checkpoints])
        self.lora_degen = torch.stack([c["lora_degen"] for c in checkpoints])
        self.bias = torch.cat([c["bias"] for c in checkpoints], dim=1)
        self.debias = torch.cat([c["debias"] for c in checkpoints], dim=1)
        self.select_weight = torch.cat([c["select_weight"] for c in checkpoints])
        self.select_mean_diff = torch.cat([c["select_mean_diff"] for c in checkpoints])
        self.imp_center = torch.stack([c["imp_center"].reshape(()) for c in checkpoints])
        self.imp_slope = torch.stack([c["imp_slope"].reshape(()) for c in checkpoints])
        self.eta = eta
        self.st_step = st_step
        self.n_step = 51
        self.t_counter = 0
        self.org_forward = org_module.forward
        org_module.forward = self.forward

    def selector(self, x):
        x = x.unsqueeze(1)
        x_diff = x - self.select_mean_diff.unsqueeze(0).unsqueeze(2)
        x_diff_norm = x_diff / x_diff.norm(dim=3, keepdim=True)
        cont = torch.einsum("nds,bntd->bnts", self.select_weight, x_diff_norm) ** 2
        select_scale = torch.sigmoid(
            self.imp_slope.unsqueeze(0).unsqueeze(-1)
            * (cont.sum(dim=-1) - self.imp_center.unsqueeze(0).unsqueeze(-1))
        )
        select_scale, select_idx = select_scale.max(dim=1, keepdim=True)
        return select_idx, select_scale

    def forward(self, x):
        x = self.org_forward(x)
        self.t_counter += 1
        if self.t_counter > self.st_step:
            select_idx, select_scale = self.selector(x)
            debias = self.debias.squeeze(0)[select_idx.squeeze(1)]
            x_debias = x - debias
            update_mat_sel = self.lora_update[select_idx.squeeze(1)]
            degen_mat_sel = self.lora_degen[select_idx.squeeze(1)]
            mod_x = torch.einsum("btdh,btd->bth", update_mat_sel, x_debias)
            degen_up = torch.einsum("btdh,bth->btd", degen_mat_sel, mod_x)
            bias = self.bias.squeeze(0)[select_idx.squeeze(1)]
            mod_x_bias = self.eta * (bias + degen_up)
            if self.t_counter == self.n_step:
                self.t_counter = 0
            return (1 - select_scale.permute(0, 2, 1)) * x + select_scale.permute(0, 2, 1) * mod_x_bias
        else:
            return x
