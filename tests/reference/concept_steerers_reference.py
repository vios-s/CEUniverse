# MIT License — Copyright (c) 2026 CEUniverse authors
"""Functions retyped from ``kim-dahye/steerers`` at 52442c4 (no licence stated) to check the port against.

Sources: ``training/k_sparse_autoencoder.py``, ``train_ksae.py``, ``utils/hooks.py`` and ``unsafe_gen_sd14.py``.
Only logging, saving and unused branches are left out.
"""
from __future__ import annotations

import torch
from torch import nn


class SparseAutoencoder(nn.Module):
    def __init__(self, n_dirs_local, d_model, k, auxk, dead_steps_threshold, auxk_coef):
        super().__init__()
        self.n_dirs = n_dirs_local
        self.k = k
        self.auxk = auxk
        self.auxk_coef = auxk_coef
        self.encoder = nn.Linear(d_model, n_dirs_local, bias=False)
        self.decoder = nn.Linear(n_dirs_local, d_model, bias=False)
        self.pre_bias = nn.Parameter(torch.zeros(d_model))
        self.latent_bias = nn.Parameter(torch.zeros(n_dirs_local))
        self.register_buffer("stats_last_nonzero", torch.zeros(n_dirs_local, dtype=torch.long))

        def auxk_mask_fn(x):
            dead_mask = self.stats_last_nonzero > dead_steps_threshold
            x.data *= dead_mask
            return x

        self.auxk_mask_fn = auxk_mask_fn
        self.decoder.weight.data = self.encoder.weight.data.T.clone()
        self.decoder.weight.data = self.decoder.weight.data.T.contiguous().T
        self.mse_scale = 1
        unit_norm_decoder_(self)

    def encode_without_topk(self, x):
        x = x - self.pre_bias
        return torch.relu(self.encoder(x) + self.latent_bias)

    def forward(self, x):
        x = x - self.pre_bias
        latents_pre_act = self.encoder(x) + self.latent_bias
        vals, inds = torch.topk(latents_pre_act, k=self.k, dim=-1)
        with torch.no_grad():
            tmp = torch.zeros_like(self.stats_last_nonzero)
            tmp.scatter_add_(0, inds.reshape(-1), (vals > 1e-3).to(tmp.dtype).reshape(-1))
            self.stats_last_nonzero *= 1 - tmp.clamp(max=1)
            self.stats_last_nonzero += 1
        auxk_vals, auxk_inds = torch.topk(self.auxk_mask_fn(latents_pre_act), k=self.auxk, dim=-1)
        vals = torch.relu(vals)
        auxk_vals = torch.relu(auxk_vals)
        recons = self.decode_sparse(inds, vals)
        mse_loss = self.mse_scale * self.mse(recons, x)
        auxk_recons = self.decode_sparse(auxk_inds, auxk_vals)
        auxk_loss = self.auxk_coef * self.normalized_mse(
            auxk_recons, x - recons.detach() + self.pre_bias.detach()
        ).nan_to_num(0)
        return recons, mse_loss + auxk_loss, auxk_vals

    def decode_sparse(self, inds, vals):
        rows, cols = inds.shape[0], self.n_dirs
        row_indices = torch.arange(rows).unsqueeze(1).expand(-1, inds.shape[1]).reshape(-1)
        indices = torch.stack([row_indices.to(inds.device), inds.reshape(-1)])
        sparse_tensor = torch.sparse_coo_tensor(indices, vals.reshape(-1), torch.Size([rows, cols]))
        return torch.sparse.mm(sparse_tensor, self.decoder.weight.T) + self.pre_bias

    def mse(self, recons, x):
        return ((recons - x) ** 2).mean()

    def normalized_mse(self, recon, xs):
        xs_mu = xs.mean(dim=0)
        return self.mse(recon, xs) / self.mse(xs_mu[None, :].broadcast_to(xs.shape), xs)


def unit_norm_decoder_(autoencoder):
    autoencoder.decoder.weight.data /= autoencoder.decoder.weight.data.norm(dim=0)


def unit_norm_decoder_grad_adjustment_(autoencoder):
    autoencoder.decoder.weight.grad += (
        torch.einsum("bn,bn->n", autoencoder.decoder.weight.data, autoencoder.decoder.weight.grad)
        * autoencoder.decoder.weight.data
        * -1
    )


def weighted_average(points, weights):
    weights = weights / weights.sum()
    return (points * weights.view(-1, 1)).sum(dim=0)


@torch.no_grad()
def geometric_median_objective(median, points, weights):
    norms = torch.linalg.norm(points - median.view(1, -1), dim=1)
    return (norms * weights).sum()


@torch.no_grad()
def compute_geometric_median(points, eps=1e-6, maxiter=100, ftol=1e-20):
    weights = torch.ones((points.shape[0],), device=points.device)
    new_weights = weights
    median = weighted_average(points, weights)
    objective_value = geometric_median_objective(median, points, weights)
    for _ in range(maxiter):
        prev_obj_value = objective_value
        norms = torch.linalg.norm(points - median.view(1, -1), dim=1)
        new_weights = weights / torch.clamp(norms, min=eps)
        median = weighted_average(points, new_weights)
        objective_value = geometric_median_objective(median, points, weights)
        if abs(prev_obj_value - objective_value) <= ftol * objective_value:
            break
    return weighted_average(points, new_weights)


def train_ksae_on_sd(ae, next_batch, *, batch_size, total_training_tokens, lr, eps):
    optimizer = torch.optim.Adam(ae.parameters(), lr=lr, eps=eps, fused=True)
    stats_acts_sample = torch.cat([next_batch().cpu() for _ in range(8)], dim=0)
    ae.pre_bias.data = compute_geometric_median(stats_acts_sample[:32768].float().cpu()).float()
    mse_scale = 1 / ((stats_acts_sample.float().mean(dim=0) - stats_acts_sample.float()) ** 2).mean()
    ae.mse_scale = mse_scale.item()
    n_training_tokens = n_aux_steps = 0
    while n_training_tokens < total_training_tokens:
        optimizer.zero_grad()
        _, loss, auxk_vals = ae(next_batch())
        n_aux_steps += bool((auxk_vals > 0).any())
        n_training_tokens += batch_size
        loss.backward()
        unit_norm_decoder_(ae)
        unit_norm_decoder_grad_adjustment_(ae)
        optimizer.step()
    return n_aux_steps


@torch.no_grad()
def add_feature_on_text_prompt(sae, steering_feature, module, input, output):
    return ((output[0] + steering_feature.unsqueeze(0)),)


@torch.no_grad()
def minus_feature_on_text_prompt(sae, steering_feature, module, input, output):
    return ((output[0] - steering_feature.unsqueeze(0)),)


def modulate_hook_prompt(sae, steering_feature, block):
    call_counter = {"count": 0}

    def hook_function(*args, **kwargs):
        call_counter["count"] += 1
        if call_counter["count"] == 1:
            return add_feature_on_text_prompt(sae, steering_feature, *args, **kwargs)
        return minus_feature_on_text_prompt(sae, steering_feature, *args, **kwargs)

    return hook_function


@torch.no_grad()
def steering_feature(sae, concept_activations, strength):
    """``activation_modulation_across_prompt``: ``diff`` is the layer output of the concept prompt, ``[L, D]``."""
    activated = sae.encode_without_topk(concept_activations)
    mask = activated * strength
    return mask @ sae.decoder.weight.T
