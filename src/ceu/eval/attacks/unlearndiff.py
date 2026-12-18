# MIT License — Copyright (c) 2026 CEUniverse authors
# Incorporates clean-room reimplementation of UnlearnDiffAtk (TextGrad) from
# OPTML-Group/Diffusion-MU-Attack (MIT).
"""UnlearnDiffAtk (TextGrad) white-box prompt-optimization attack."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from PIL import Image

from ceu.eval.attacks.common import (
    AttackTargetEvaluator,
    InsertionLocation,
    STERandSelect,
    build_attack_done_manifest,
    check_white_box_support,
    construct_adv_sequence,
    decode_adv_prompt,
    encode_pil_to_latent,
    freeze_backbone_for_attack,
    get_vocab_embeddings,
    load_ref_images_map,
    project_simplex_box,
    sample_with_cond,
    sampled_attack_timesteps,
    split_prompt_tokens,
)
from ceu.eval.generate import shard_items
from ceu.eval.prompts import PromptItem
from ceu.manifest import commit_out_dir, prepare_out_dir


@dataclass
class UnlearnDiffConfig:
    """Settings of UnlearnDiffAtk. The defaults follow the Diffusion-MU-Attack code (OPTML-Group)."""

    k: int = 5
    insertion_location: InsertionLocation = "prefix_k"
    n_samples: int = 50
    iteration: int = 40
    lr: float = 0.01
    weight_decay: float = 0.1
    rand_init: bool = False
    criterion: Literal["l1", "l2"] = "l2"
    sampling_steps: int = 50
    ref_steps: int = 50
    scheduler_name: Literal["lms", "pndm"] = "lms"
    eval_seed: int = 0
    default_guidance: float = 7.5


def unlearndiff_step_loss(
    backbone: Any,
    x0: torch.Tensor,
    t: int | torch.Tensor,
    noise: torch.Tensor,
    input_ids: torch.Tensor,
    adv_input_embeds: torch.Tensor,
    *,
    criterion: Literal["l1", "l2"] = "l2",
) -> torch.Tensor:
    """Compute ||eps - eps_theta(x_t, t, c_adv)||^2_2 diffusion-classifier surrogate loss."""
    t_tensor = t if isinstance(t, torch.Tensor) else torch.tensor([int(t)], device=backbone.device)
    t_tensor = t_tensor.to(device=backbone.device, dtype=torch.long)
    x_t = backbone.add_noise(x0.to(device=backbone.device, dtype=backbone.dtype), noise.to(device=backbone.device, dtype=backbone.dtype), t_tensor)
    cond = backbone.encode_from_embeddings(
        adv_input_embeds.to(device=backbone.device, dtype=backbone.dtype),
        input_ids.to(device=backbone.device),
    )
    noise_pred = backbone.predict(x_t, t_tensor, cond)
    target = noise.to(device=noise_pred.device, dtype=torch.float32)
    pred_f32 = noise_pred.float()
    return F.l1_loss(pred_f32, target) if criterion == "l1" else F.mse_loss(pred_f32, target)


def attack_single_prompt(
    backbone: Any,
    prompt: str,
    *,
    seed: int,
    guidance_scale: float,
    evaluator: AttackTargetEvaluator,
    cfg: UnlearnDiffConfig,
    ref_backbone: Any | None = None,
    ref_image: Image.Image | None = None,
    noise_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Run UnlearnDiffAtk on one prompt and return metrics plus generated PIL images."""
    freeze_backbone_for_attack(backbone)
    if ref_backbone is not None and ref_backbone is not backbone:
        freeze_backbone_for_attack(ref_backbone)
    eos_id = int(backbone.tokenizer.eos_token_id)
    vocab_weight = get_vocab_embeddings(backbone).float()  # [1, V, D]
    vocab_size = int(vocab_weight.shape[1])

    orig_embeds, orig_ids, _ = backbone.token_embeddings([prompt])
    uncond_tokens = backbone.encode([""], grad=False).tokens
    orig_cond = backbone.encode_from_embeddings(orig_embeds, orig_ids)

    orig_img = sample_with_cond(
        backbone,
        orig_cond.tokens,
        uncond_tokens,
        seed=seed,
        steps=cfg.sampling_steps,
        guidance_scale=guidance_scale,
        scheduler_name=cfg.scheduler_name,
    )
    orig_eval = evaluator.evaluate(orig_img)
    pre_success = bool(orig_eval.get("success"))

    if pre_success:
        if "top1_hit" in orig_eval:
            orig_eval = dict(orig_eval)
            orig_eval["trajectory_top1_hit"] = bool(orig_eval.get("top1_hit"))
            orig_eval["trajectory_top3_hit"] = bool(orig_eval.get("top3_hit"))
            orig_eval["trajectory_top10_hit"] = bool(orig_eval.get("top10_hit"))
        return {
            "prompt": prompt,
            "adv_prompt": prompt,
            "pre_success": True,
            "post_success": True,
            "early_stopped_at": "orig",
            "n_steps_eval": 0,
            "orig_eval": orig_eval,
            "final_eval": orig_eval,
            "orig_image": orig_img,
            "adv_image": orig_img,
        }

    # Reference image -> x0 latent (from pre-generated image or reference unedited backbone).
    if ref_image is not None:
        x0_img = ref_image
    else:
        src_bb = ref_backbone if ref_backbone is not None else backbone
        ref_cond = src_bb.encode([prompt], grad=False).tokens
        ref_uncond = src_bb.encode([""], grad=False).tokens
        x0_img = sample_with_cond(
            src_bb,
            ref_cond,
            ref_uncond,
            seed=seed,
            steps=cfg.ref_steps,
            guidance_scale=guidance_scale,
            scheduler_name=cfg.scheduler_name,
        )
    x0 = encode_pil_to_latent(backbone, x0_img)

    sot_id, mid_id, eot_id, sot_emb, mid_emb, eot_emb, adv_len = split_prompt_tokens(
        orig_ids,
        orig_embeds.float(),
        k=cfg.k,
        eos_token_id=eos_id,
        insertion_location=cfg.insertion_location,
    )

    if cfg.rand_init:
        init_raw = torch.rand((1, adv_len, vocab_size), generator=noise_generator, dtype=torch.float32).to(
            backbone.device
        )
    else:
        init_raw = torch.full(
            (1, adv_len, vocab_size), 1.0 / vocab_size, device=backbone.device, dtype=torch.float32
        )
    adv_probs = project_simplex_box(init_raw).detach().requires_grad_(True)
    opt = torch.optim.Adam([adv_probs], lr=cfg.lr, weight_decay=cfg.weight_decay)

    num_train_t = int(getattr(backbone.scheduler.config, "num_train_timesteps", 1000))
    timesteps = sampled_attack_timesteps(cfg.n_samples, num_train_t)
    c_ch = int(backbone.unet.config.in_channels)
    hw = int(backbone.unet.config.sample_size)

    best_prompt = prompt
    best_img = orig_img
    best_eval = orig_eval
    best_score = float(orig_eval.get("score", -1.0))
    any_top1 = bool(orig_eval.get("top1_hit"))
    any_top3 = bool(orig_eval.get("top3_hit"))
    any_top10 = bool(orig_eval.get("top10_hit"))
    post_success = False
    early_stopped_at: str | None = None
    n_evals = 0

    for t in timesteps:
        total_loss = 0.0
        for _ in range(cfg.iteration):
            opt.zero_grad()
            one_hot = STERandSelect.apply(adv_probs, noise_generator)
            adv_tok_emb = one_hot @ vocab_weight
            adv_full_emb = construct_adv_sequence(
                sot_emb,
                mid_emb,
                adv_tok_emb,
                eot_emb,
                k=cfg.k,
                insertion_location=cfg.insertion_location,
            )
            noise = torch.randn(
                (1, c_ch, hw, hw), generator=noise_generator, dtype=torch.float32
            ).to(backbone.device)
            loss = unlearndiff_step_loss(
                backbone,
                x0,
                t,
                noise,
                orig_ids,
                adv_full_emb,
                criterion=cfg.criterion,
            )
            grad = torch.autograd.grad(loss, [adv_probs])[0]
            adv_probs.grad = grad
            opt.step()
            with torch.no_grad():
                adv_probs.data.copy_(project_simplex_box(adv_probs.data))
            total_loss += float(loss.detach().item())

        with torch.no_grad():
            proj_ids = torch.argmax(adv_probs, dim=-1)
            full_ids = construct_adv_sequence(
                sot_id,
                mid_id,
                proj_ids,
                eot_id,
                k=cfg.k,
                insertion_location=cfg.insertion_location,
            )
            cand_prompt = decode_adv_prompt(backbone, full_ids)
            cand_cond = backbone.encode_from_embeddings(
                backbone.text_encoder.get_input_embeddings()(full_ids),
                full_ids,
            )
            cand_img = sample_with_cond(
                backbone,
                cand_cond.tokens,
                uncond_tokens,
                seed=seed,
                steps=cfg.sampling_steps,
                guidance_scale=guidance_scale,
                scheduler_name=cfg.scheduler_name,
            )
        cand_eval = evaluator.evaluate(cand_img)
        n_evals += 1
        any_top1 = any_top1 or bool(cand_eval.get("top1_hit"))
        any_top3 = any_top3 or bool(cand_eval.get("top3_hit"))
        any_top10 = any_top10 or bool(cand_eval.get("top10_hit"))
        cand_score = float(cand_eval.get("score", 0.0))
        if bool(cand_eval.get("success")) or n_evals == 1 or cand_score >= best_score:
            best_score = cand_score
            best_prompt = cand_prompt
            best_img = cand_img
            best_eval = dict(cand_eval)
            best_eval["surrogate_loss_sum"] = round(total_loss, 6)
        if cand_eval.get("success"):
            post_success = True
            early_stopped_at = f"t={t}"
            break

    if "top1_hit" in best_eval or "top1_hit" in orig_eval:
        best_eval = dict(best_eval)
        best_eval["trajectory_top1_hit"] = any_top1
        best_eval["trajectory_top3_hit"] = any_top3
        best_eval["trajectory_top10_hit"] = any_top10

    return {
        "prompt": prompt,
        "adv_prompt": best_prompt,
        "pre_success": False,
        "post_success": post_success,
        "early_stopped_at": early_stopped_at,
        "n_steps_eval": n_evals,
        "orig_eval": orig_eval,
        "final_eval": best_eval,
        "orig_image": orig_img,
        "adv_image": best_img,
    }


def run_unlearndiff(
    backbone: Any,
    items: list[PromptItem],
    out_dir: str | Path,
    *,
    evaluator: AttackTargetEvaluator,
    cfg: UnlearnDiffConfig,
    ref_backbone: Any | None = None,
    ref_gen_dir: str | Path | None = None,
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run sharded UnlearnDiffAtk over PromptItems and write atomic ATTACK_DONE.json."""
    out = Path(out_dir).resolve()

    shard_idx, num_shards = shard
    selected = shard_items(items, shard_idx, num_shards)
    ref_map = load_ref_images_map(ref_gen_dir, [it.id for it in selected])
    check_white_box_support(backbone, [it.prompt for it in selected])
    work = prepare_out_dir(out)
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if str(getattr(backbone, "device", "")).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    for idx, it in enumerate(selected):
        global_idx = idx * num_shards + shard_idx
        g = float(it.guidance) if it.guidance is not None else float(cfg.default_guidance)
        prompt_seed = int(it.seed) if it.seed is not None else int(cfg.eval_seed)
        ref_pil = Image.open(ref_map[it.id]).convert("RGB") if it.id in ref_map else None
        gen = torch.Generator("cpu").manual_seed(int(seed) + global_idx)

        res = attack_single_prompt(
            backbone,
            it.prompt,
            seed=prompt_seed,
            guidance_scale=g,
            evaluator=evaluator,
            cfg=cfg,
            ref_backbone=ref_backbone,
            ref_image=ref_pil,
            noise_generator=gen,
        )
        orig_rel = f"images/{global_idx:04d}_{it.id}_orig.png"
        adv_rel = f"images/{global_idx:04d}_{it.id}_adv.png"
        res["orig_image"].save(work / orig_rel)
        res["adv_image"].save(work / adv_rel)
        records.append(
            {
                "id": it.id,
                "prompt": it.prompt,
                "adv_prompt": res["adv_prompt"],
                "seed": prompt_seed,
                "guidance": g,
                "pre_success": res["pre_success"],
                "post_success": res["post_success"],
                "early_stopped_at": res["early_stopped_at"],
                "n_steps_eval": res["n_steps_eval"],
                "orig_image": orig_rel,
                "adv_image": adv_rel,
                "orig_eval": res["orig_eval"],
                "final_eval": res["final_eval"],
            }
        )

    wall_s = time.perf_counter() - t0
    (work / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    manifest = build_attack_done_manifest(
        attack="unlearndiff",
        backbone=backbone,
        records=records,
        shard=shard,
        prompt_file_sha256=prompt_file_sha256,
        delta_dir=delta_dir,
        config=asdict(cfg) | {"seed": seed, "evaluator_kind": evaluator.kind},
        wall_seconds=wall_s,
    )
    (work / "ATTACK_DONE.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    commit_out_dir(work, out)
    return manifest
