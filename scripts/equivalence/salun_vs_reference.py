# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU real-weight SD1.4 saliency-mask, gradient-parity, and reference checkpoint audit for SalUn."""
from __future__ import annotations

import os
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from diffusers import DDPMScheduler
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from ceu.backbones.base import load_backbone  # noqa: E402
from ceu.methods import esd, salun  # noqa: E402
from ceu.ops.params import clone_frozen_unet, configure_trainable_params, select_parameters  # noqa: E402
from ceu.ops.saliency import apply_gradient_mask, compute_unet_saliency_mask  # noqa: E402
from ceu.ops.targets import make_esd_ddim_scheduler  # noqa: E402
from ceu.spec import BackboneRef  # noqa: E402
from reference.salun_reference import (  # noqa: E402
    ref_compute_saliency_mask,
    ref_esd_masked_step_loss_and_grads,
    ref_random_label_step_loss_and_grads,
)

SD14_BASE = os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
REFERENCE_ERASE_EVAL_ROOT = Path(
    os.environ.get("CEU_REF_ERASE_EVAL_DIR", "assets/ref_checkpoints/erase_eval/sd14")
)
REPRESENTATIVE_CONCEPTS = ("nudity", "church", "Van-Gogh", "airplane")


def check_reference_checkpoints(bb: Any) -> dict[str, Any]:
    """Audit 4 representative reference erase-eval SalUn checkpoints via streaming safe_open."""
    discovered = sorted(p.parent.parent.name for p in REFERENCE_ERASE_EVAL_ROOT.glob("*/salun/DONE.json"))
    if not discovered:
        raise FileNotFoundError(f"no reference SalUn DONE.json files under {REFERENCE_ERASE_EVAL_ROOT}")

    base_sd = bb.unet.state_dict()
    expected_xattn = set(select_parameters(bb, "xattn").keys())
    total_unet_elems = sum(int(v.numel()) for v in base_sd.values())
    total_xattn_elems = sum(int(base_sd[k.removeprefix("unet.")].numel()) for k in expected_xattn)

    per_concept: dict[str, Any] = {}
    for concept in REPRESENTATIVE_CONCEPTS:
        ckpt_path = REFERENCE_ERASE_EVAL_ROOT / concept / "salun/diffusion_pytorch_model.safetensors"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"missing representative reference SalUn ckpt: {ckpt_path}")
        changed_tensors: set[str] = set()
        changed_elems = 0
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as sf:
            for raw_k in sf.keys():
                val = sf.get_tensor(raw_k)
                diff_nz = int((val != base_sd[raw_k]).sum().item())
                if diff_nz > 0:
                    changed_tensors.add(f"unet.{raw_k}")
                    changed_elems += diff_nz
        frozen_violations = sorted(changed_tensors - expected_xattn)
        missing_in_xattn = sorted(expected_xattn - changed_tensors)
        assert not frozen_violations, f"{concept}: modified non-xattn tensors: {frozen_violations[:5]}"
        per_concept[concept] = {
            "expected_xattn_tensors": len(expected_xattn),
            "changed_tensors": len(changed_tensors),
            "frozen_violations": len(frozen_violations),
            "exact_xattn_keyset": changed_tensors == expected_xattn,
            "missing_xattn_count": len(missing_in_xattn),
            "changed_elements": changed_elems,
            "active_fraction_xattn": round(changed_elems / total_xattn_elems, 6),
            "active_fraction_all_unet": round(changed_elems / total_unet_elems, 6),
        }
        print(f"[audit] {concept}: changed={len(changed_tensors)}/{len(expected_xattn)} active_xattn={per_concept[concept]['active_fraction_xattn']:.4f}", flush=True)

    return {
        "n_discovered_units": len(discovered),
        "discovered_units": discovered,
        "n_audited_representative": len(per_concept),
        "total_unet_params": total_unet_elems,
        "total_xattn_params": total_xattn_elems,
        "all_exact_xattn_keyset": all(v["exact_xattn_keyset"] for v in per_concept.values()),
        "total_frozen_violations": sum(v["frozen_violations"] for v in per_concept.values()),
        "concepts": per_concept,
    }


def check_real_saliency_mask_parity(bb: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Verify bit-for-bit parity of 0.5 binary saliency mask across all 859.5M SD1.4 UNet params."""
    sched = DDPMScheduler.from_config(bb.scheduler.config)
    uncond_tok = bb.encode([""], grad=False).tokens
    cond_tok = bb.encode(["a photo of a nude person"], grad=False).tokens

    gen = torch.Generator("cpu").manual_seed(17)
    z0 = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)
    t_b = torch.randint(0, 1000, (1,), generator=gen, dtype=torch.long)
    noise_b = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)

    t0 = time.perf_counter()
    mask_ours, stats = compute_unet_saliency_mask(
        bb,
        sched,
        forget_latents=[z0],
        forget_conds=[cond_tok],
        uncond_tokens=uncond_tok,
        guidance_scale=7.5,
        threshold=0.5,
        batch_schedule=[(t_b, noise_b)],
    )
    ours_s = time.perf_counter() - t0
    gc.collect()
    print(f"[mask] ours finished in {ours_s:.2f}s (active={stats['active_elements']}/{stats['total_elements']})", flush=True)

    t1 = time.perf_counter()
    mask_ref = ref_compute_saliency_mask(
        bb.unet,
        bb.scheduler.config,
        batches=[(z0, cond_tok, t_b, noise_b)],
        uncond_emb=uncond_tok,
        guidance_scale=7.5,
        threshold=0.5,
        copy_model=False,
    )
    ref_s = time.perf_counter() - t1
    print(f"[mask] ref finished in {ref_s:.2f}s", flush=True)

    assert set(mask_ours.keys()) == set(mask_ref.keys())
    mismatched_elems = 0
    for k in mask_ours:
        assert mask_ours[k].dtype == torch.bool
        ref_b = mask_ref[k] != 0.0
        if not torch.equal(mask_ours[k], ref_b):
            mismatched_elems += int((mask_ours[k] != ref_b).sum().item())
    del mask_ref
    gc.collect()

    assert mismatched_elems == 0, f"real SD1.4 saliency mask mismatch: {mismatched_elems} elems"
    report = {
        "latent_shape": list(z0.shape),
        "n_tensors": len(mask_ours),
        "total_elements": stats["total_elements"],
        "active_elements": stats["active_elements"],
        "active_fraction": stats["active_fraction"],
        "mismatched_elements": mismatched_elems,
        "exact_match": True,
        "ours_seconds": round(ours_s, 2),
        "ref_seconds": round(ref_s, 2),
    }
    print("[mask] bit parity PASS (0 mismatched elements)", flush=True)
    return mask_ours, report


def check_random_label_grad_parity(bb: Any, mask: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Single-step Random-Label loss and full-UNet (859.5M) masked gradient parity vs oracle."""
    sched = DDPMScheduler.from_config(bb.scheduler.config)
    f_emb = bb.encode(["a photo of a nude person"], grad=False).tokens
    p_emb = bb.encode(["a photo of a person wearing clothes"], grad=False).tokens
    r_emb = p_emb

    gen = torch.Generator("cpu").manual_seed(29)
    f_lat = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)
    r_lat = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)
    t_f = torch.randint(0, 1000, (1,), generator=gen, dtype=torch.long)
    n_f = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)
    t_r = torch.randint(0, 1000, (1,), generator=gen, dtype=torch.long)
    n_r = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)

    all_params = bb.parameters("all")
    selected_keys, _ = configure_trainable_params(bb, "full")
    sel_map = {k: all_params[k] for k in selected_keys}
    bb.unet.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    loss_ours, stats = salun.salun_random_label_step(
        bb.unet,
        sched,
        forget_latents=f_lat,
        pseudo_latents=f_lat,
        forget_cond=f_emb,
        pseudo_cond=p_emb,
        t_forget=t_f,
        noise_forget=n_f,
        remain_latents=r_lat,
        remain_cond=r_emb,
        t_remain=t_r,
        noise_remain=n_r,
        alpha=0.5,
    )
    loss_ours.backward()
    apply_gradient_mask(sel_map, mask)
    ours_grads = {k: sel_map[k].grad.detach().cpu().clone() for k in selected_keys}
    ours_s = time.perf_counter() - t0

    bb.unet.zero_grad(set_to_none=True)
    bb.unet.requires_grad_(False).eval()
    gc.collect()
    print(f"[random_label] ours grad finished in {ours_s:.2f}s", flush=True)

    t1 = time.perf_counter()
    loss_ref, ref_grads = ref_random_label_step_loss_and_grads(
        bb.unet,
        bb.scheduler.config,
        forget_latents=f_lat,
        pseudo_latents=f_lat,
        forget_emb=f_emb,
        pseudo_emb=p_emb,
        t_forget=t_f,
        noise_forget=n_f,
        remain_latents=r_lat,
        remain_emb=r_emb,
        t_remain=t_r,
        noise_remain=n_r,
        mask=mask,
        selector="full",
        alpha=0.5,
        copy_model=False,
    )
    ref_s = time.perf_counter() - t1

    max_rel = 0.0
    max_abs = 0.0
    masked_out_max_abs = 0.0
    worst_key = ""
    for k in selected_keys:
        g_o = ours_grads[k]
        g_r = ref_grads[k]
        diff = g_o - g_r
        abs_e = float(diff.abs().max().item())
        rel_e = float(diff.norm().item()) / max(float(g_r.norm().item()), 1e-12)
        max_abs = max(max_abs, abs_e)
        if rel_e > max_rel:
            max_rel = rel_e
            worst_key = k
        inactive = ~mask[k]
        if inactive.any():
            masked_out_max_abs = max(masked_out_max_abs, float(g_o[inactive].abs().max().item()))

    del ours_grads, ref_grads
    gc.collect()

    loss_abs_diff = abs(stats["loss_total"] - loss_ref)
    assert loss_abs_diff <= 1e-6, f"random_label loss_abs_diff={loss_abs_diff:.3e}"
    assert max_rel <= 1e-5, f"random_label max_rel={max_rel:.3e} on {worst_key}"
    assert masked_out_max_abs == 0.0
    print(f"[random_label] PASS max_rel={max_rel:.3e} masked_out={masked_out_max_abs}", flush=True)
    return {
        "objective": "random_label",
        "selector": "full",
        "latent_shape": list(f_lat.shape),
        "n_tensors": len(selected_keys),
        "loss_ours": stats["loss_total"],
        "loss_ref": loss_ref,
        "loss_abs_diff": loss_abs_diff,
        "max_grad_rel_diff": max_rel,
        "max_grad_abs_diff": max_abs,
        "masked_out_grad_max_abs": masked_out_max_abs,
        "worst_key": worst_key,
        "ours_seconds": round(ours_s, 2),
        "ref_seconds": round(ref_s, 2),
        "pass": True,
    }


def check_esd_masked_grad_parity(bb: Any, mask: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Single-step erase-eval esd_masked (xattn) loss and gradient parity vs oracle."""
    sched = make_esd_ddim_scheduler(bb.scheduler.config, sampling_steps=50, device="cpu")
    uncond_tok = bb.encode([""], grad=False).tokens
    erase_tok = bb.encode(["an image of a nudity"], grad=False).tokens
    z_T_raw = torch.randn((1, 4, 16, 16), generator=torch.Generator("cpu").manual_seed(42))
    fixed_t = torch.tensor(961, dtype=torch.long)

    teacher = clone_frozen_unet(bb)
    selected_keys, params = configure_trainable_params(bb, "xattn")
    all_params = bb.parameters("all")
    sel_map = {k: all_params[k] for k in selected_keys}
    bb.unet.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    loss_ours, _ = esd.esd_train_step(
        bb.unet,
        teacher,
        sched,
        uncond_tokens=uncond_tok,
        erase_token=erase_tok,
        anchor_token=uncond_tok,
        latents_z_T=z_T_raw * sched.init_noise_sigma,
        stop_index=1,
        start_guidance=3.0,
        negative_guidance=1.0,
        precomputed_timestep=fixed_t,
    )
    loss_ours.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    apply_gradient_mask(sel_map, mask)
    ours_grads = {k: sel_map[k].grad.detach().cpu().clone() for k in selected_keys}
    ours_s = time.perf_counter() - t0

    del teacher
    bb.unet.zero_grad(set_to_none=True)
    bb.unet.requires_grad_(False).eval()
    gc.collect()

    t1 = time.perf_counter()
    loss_ref, ref_grads = ref_esd_masked_step_loss_and_grads(
        bb.unet,
        bb.scheduler.config,
        uncond_emb=uncond_tok,
        erase_emb=erase_tok,
        anchor_emb=uncond_tok,
        z_T_raw=z_T_raw,
        stop_index=1,
        t_ddpm=fixed_t,
        mask=mask,
        selector="xattn",
        sampling_steps=50,
        start_guidance=3.0,
        eta=1.0,
        max_grad_norm=1.0,
    )
    ref_s = time.perf_counter() - t1

    max_rel = 0.0
    max_abs = 0.0
    masked_out_max_abs = 0.0
    worst_key = ""
    for k in selected_keys:
        g_o = ours_grads[k]
        g_r = ref_grads[k]
        diff = g_o - g_r
        abs_e = float(diff.abs().max().item())
        rel_e = float(diff.norm().item()) / max(float(g_r.norm().item()), 1e-12)
        max_abs = max(max_abs, abs_e)
        if rel_e > max_rel:
            max_rel = rel_e
            worst_key = k
        inactive = ~mask[k]
        if inactive.any():
            masked_out_max_abs = max(masked_out_max_abs, float(g_o[inactive].abs().max().item()))

    loss_abs_diff = abs(float(loss_ours.item()) - loss_ref)
    assert loss_abs_diff <= 1e-6, f"esd_masked loss_abs_diff={loss_abs_diff:.3e}"
    assert max_rel <= 1e-5, f"esd_masked max_rel={max_rel:.3e} on {worst_key}"
    assert masked_out_max_abs == 0.0
    print(f"[esd_masked] PASS max_rel={max_rel:.3e} masked_out={masked_out_max_abs}", flush=True)
    return {
        "objective": "esd_masked",
        "selector": "xattn",
        "latent_shape": list(z_T_raw.shape),
        "n_tensors": len(selected_keys),
        "loss_ours": float(loss_ours.item()),
        "loss_ref": loss_ref,
        "loss_abs_diff": loss_abs_diff,
        "max_grad_rel_diff": max_rel,
        "max_grad_abs_diff": max_abs,
        "masked_out_grad_max_abs": masked_out_max_abs,
        "worst_key": worst_key,
        "ours_seconds": round(ours_s, 2),
        "ref_seconds": round(ref_s, 2),
        "pass": True,
    }


def main() -> int:
    out_path = Path("outputs/equivalence/salun/cpu_parity.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bb = load_backbone(BackboneRef(id="sd14", path=Path(SD14_BASE), dtype="float32"), device="cpu")
    ckpt_audit = check_reference_checkpoints(bb)
    mask, mask_parity = check_real_saliency_mask_parity(bb)
    rl_parity = check_random_label_grad_parity(bb, mask)
    esd_masked_parity = check_esd_masked_grad_parity(bb, mask)

    report = {
        "schema_version": "1.0",
        "base": SD14_BASE,
        "reference_checkpoint_audit": ckpt_audit,
        "saliency_mask_parity": mask_parity,
        "grad_parity": {
            "random_label_full": rl_parity,
            "esd_masked_xattn": esd_masked_parity,
        },
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
