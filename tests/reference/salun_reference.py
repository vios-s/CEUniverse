# MIT License — Copyright (c) 2026 CEUniverse authors
# Mathematical test-oracle transcription for OPTML-Group/Unlearn-Saliency
# (SD/train-scripts/{generate_mask,random_label,nsfw_removal}.py, MIT) and
# masked-ESD compatibility preset (fmp453/erase-eval@37426f4, no LICENSE file).
"""Reference oracles for SalUn saliency mask, random-label, and masked-ESD tests."""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler


def ref_select_trainable(name: str, selector: str) -> bool:
    """Reference parameter predicate for OPTML-Group/Unlearn-Saliency and erase-eval."""
    if selector == "full":
        return True
    if selector == "xattn":
        return "attn2" in name
    if selector == "selfattn":
        return "attn1" in name
    if selector == "noxattn":
        return (
            (not name.startswith("time_embedding."))
            and (not name.startswith("conv_norm_out."))
            and (not name.startswith("conv_out."))
            and ("attn2" not in name)
        )
    raise ValueError(f"unsupported reference selector: {selector!r}")


def ref_compute_saliency_mask(
    unet: nn.Module,
    scheduler_config: Any,
    *,
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    uncond_emb: torch.Tensor,
    guidance_scale: float = 7.5,
    threshold: float = 0.5,
    copy_model: bool = True,
) -> dict[str, torch.Tensor]:
    """Literal transcription of Unlearn-Saliency/SD/train-scripts/generate_mask.py."""
    model = copy.deepcopy(unet) if copy_model else unet
    was_training = model.training
    prev_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    sched = DDPMScheduler.from_config(scheduler_config)
    criteria = nn.MSELoss()

    gradients: dict[str, torch.Tensor] = {
        f"unet.{name}": torch.zeros_like(param.detach().cpu(), dtype=torch.float32)
        for name, param in model.named_parameters()
    }

    try:
        model.eval()
        model.requires_grad_(True)
        for z0, forget_emb, t, noise in batches:
            bs = z0.shape[0]
            null_emb = uncond_emb.expand(bs, -1, -1)
            model.zero_grad(set_to_none=True)

            forget_noisy = sched.add_noise(z0, noise, t)
            forget_out = model(forget_noisy, t, forget_emb).sample
            null_out = model(forget_noisy, t, null_emb).sample

            preds = (1.0 + guidance_scale) * forget_out - guidance_scale * null_out
            loss = -criteria(noise, preds)
            loss.backward()

            with torch.no_grad():
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        gradients[f"unet.{name}"] += param.grad.data.cpu().float()
    finally:
        model.zero_grad(set_to_none=True)
        if not copy_model:
            for name, param in model.named_parameters():
                param.requires_grad_(prev_req_grad[name])
            model.train(was_training)

    with torch.no_grad():
        for name in gradients:
            gradients[name] = torch.abs_(gradients[name])

        all_elements = -torch.cat([tensor.flatten() for tensor in gradients.values()])
        threshold_index = int(len(all_elements) * threshold)
        positions = torch.argsort(all_elements)
        del all_elements
        ranks = torch.argsort(positions)
        del positions

        hard_dict: dict[str, torch.Tensor] = {}
        start_index = 0
        for key, tensor in gradients.items():
            num_elements = tensor.numel()
            tensor_ranks = ranks[start_index : start_index + num_elements]
            threshold_tensor = torch.zeros_like(tensor_ranks, dtype=torch.float32)
            threshold_tensor[tensor_ranks < threshold_index] = 1.0
            hard_dict[key] = threshold_tensor.reshape(tensor.shape)
            start_index += num_elements
    return hard_dict


def ref_random_label_step_loss_and_grads(
    unet: nn.Module,
    scheduler_config: Any,
    *,
    forget_latents: torch.Tensor,
    pseudo_latents: torch.Tensor,
    forget_emb: torch.Tensor,
    pseudo_emb: torch.Tensor,
    t_forget: torch.Tensor,
    noise_forget: torch.Tensor,
    remain_latents: torch.Tensor,
    remain_emb: torch.Tensor,
    t_remain: torch.Tensor,
    noise_remain: torch.Tensor,
    mask: dict[str, torch.Tensor],
    selector: str = "full",
    alpha: float = 0.5,
    copy_model: bool = True,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Single-step SalUn Random-Label loss and masked gradients matching random_label.py."""
    model = copy.deepcopy(unet) if copy_model else unet
    was_training = model.training
    prev_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    sched = DDPMScheduler.from_config(scheduler_config)
    criteria = nn.MSELoss()

    selected: dict[str, nn.Parameter] = {}
    for name, param in model.named_parameters():
        keep = ref_select_trainable(name, selector)
        param.requires_grad_(keep)
        if keep:
            selected[f"unet.{name}"] = param

    try:
        model.train()
        model.zero_grad(set_to_none=True)
        remain_noisy = sched.add_noise(remain_latents, noise_remain, t_remain)
        remain_pred = model(remain_noisy, t_remain, remain_emb).sample
        remain_loss = criteria(remain_pred, noise_remain)

        forget_noisy = sched.add_noise(forget_latents, noise_forget, t_forget)
        pseudo_noisy = sched.add_noise(pseudo_latents, noise_forget, t_forget)
        forget_out = model(forget_noisy, t_forget, forget_emb).sample
        pseudo_out = model(pseudo_noisy, t_forget, pseudo_emb).sample.detach()
        forget_loss = criteria(forget_out, pseudo_out)

        loss = forget_loss + alpha * remain_loss
        loss.backward()

        grads: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for full_name, param in selected.items():
                if param.grad is not None:
                    param.grad *= mask[full_name].to(param.grad.device, dtype=param.grad.dtype)
                    grads[full_name] = param.grad.detach().cpu().clone()
        return float(loss.detach().item()), grads
    finally:
        model.zero_grad(set_to_none=True)
        if not copy_model:
            for name, param in model.named_parameters():
                param.requires_grad_(prev_req_grad[name])
            model.train(was_training)


def ref_random_label_train_steps(
    unet: nn.Module,
    scheduler_config: Any,
    *,
    step_schedule: list[tuple[torch.Tensor, ...]],
    mask: dict[str, torch.Tensor],
    selector: str = "full",
    alpha: float = 0.5,
    lr: float = 1e-5,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Multi-step Adam weight trajectory oracle matching OPTML-Group/Unlearn-Saliency."""
    model = copy.deepcopy(unet)
    model.train()
    sched = DDPMScheduler.from_config(scheduler_config)
    criteria = nn.MSELoss()

    selected: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        keep = ref_select_trainable(name, selector)
        param.requires_grad_(keep)
        if keep:
            selected.append((f"unet.{name}", param))

    optimizer = torch.optim.Adam([p for _, p in selected], lr=lr, foreach=False)
    losses: list[float] = []

    for item in step_schedule:
        f_lat, p_lat, f_emb, p_emb, t_f, n_f, r_lat, r_emb, t_r, n_r = item
        optimizer.zero_grad()

        remain_noisy = sched.add_noise(r_lat, n_r, t_r)
        remain_pred = model(remain_noisy, t_r, r_emb).sample
        remain_loss = criteria(remain_pred, n_r)

        forget_noisy = sched.add_noise(f_lat, n_f, t_f)
        pseudo_noisy = sched.add_noise(p_lat, n_f, t_f)
        forget_out = model(forget_noisy, t_f, f_emb).sample
        pseudo_out = model(pseudo_noisy, t_f, p_emb).sample.detach()
        forget_loss = criteria(forget_out, pseudo_out)

        loss = forget_loss + alpha * remain_loss
        loss.backward()

        with torch.no_grad():
            for full_name, param in selected:
                if param.grad is not None:
                    param.grad *= mask[full_name].to(param.grad.device, dtype=param.grad.dtype)
        optimizer.step()
        losses.append(float(loss.detach().item()))

    weights = {f"unet.{name}": param.detach().cpu().clone() for name, param in model.named_parameters()}
    return weights, losses


def ref_esd_masked_step_loss_and_grads(
    unet: nn.Module,
    scheduler_config: Any,
    *,
    uncond_emb: torch.Tensor,
    erase_emb: torch.Tensor,
    anchor_emb: torch.Tensor,
    z_T_raw: torch.Tensor,
    stop_index: int,
    t_ddpm: torch.Tensor,
    mask: dict[str, torch.Tensor],
    selector: str = "xattn",
    sampling_steps: int = 10,
    start_guidance: float = 3.0,
    eta: float = 1.0,
    max_grad_norm: float | None = 1.0,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Single-step erase-eval train_salun.py loss and clipped+masked gradient oracle."""
    teacher = copy.deepcopy(unet)
    teacher.eval()
    teacher.requires_grad_(False)

    student = copy.deepcopy(unet)
    student.train()

    selected: list[tuple[str, nn.Parameter]] = []
    for name, param in student.named_parameters():
        keep = ref_select_trainable(name, selector)
        param.requires_grad_(keep)
        if keep:
            selected.append((f"unet.{name}", param))

    sched = DDIMScheduler.from_config(
        scheduler_config, clip_sample=False, set_alpha_to_one=False, steps_offset=1
    )
    sched.set_timesteps(sampling_steps)

    latents = z_T_raw * sched.init_noise_sigma
    with torch.no_grad():
        was_tr = student.training
        student.eval()
        cond_batch = torch.cat([uncond_emb, erase_emb], dim=0)
        for ts in sched.timesteps[:stop_index]:
            lin = sched.scale_model_input(latents.repeat(2, 1, 1, 1), ts)
            u_out, c_out = student(lin, ts, cond_batch).sample.chunk(2)
            noise = u_out + start_guidance * (c_out - u_out)
            latents = sched.step(noise, ts, latents, eta=0.0).prev_sample
        student.train(was_tr)

        t_in = sched.scale_model_input(latents.repeat(2, 1, 1, 1), t_ddpm)
        e_0, e_p = teacher(t_in, t_ddpm, torch.cat([anchor_emb, erase_emb], dim=0)).sample.chunk(2)
        target = e_0.detach() - eta * (e_p.detach() - e_0.detach())

    s_in = sched.scale_model_input(latents, t_ddpm)
    pred = student(s_in, t_ddpm, erase_emb).sample
    loss = F.mse_loss(pred, target)
    loss.backward()

    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_([p for _, p in selected], max_grad_norm)

    grads: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for full_name, param in selected:
            if param.grad is not None:
                param.grad *= mask[full_name].to(param.grad.device, dtype=param.grad.dtype)
                grads[full_name] = param.grad.detach().cpu().clone()
    return float(loss.detach().item()), grads
