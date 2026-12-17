# MIT License — Copyright (c) 2026 CEUniverse authors
"""CPU real-weight SD1.4 parameter-mask & 1-step gradient parity check against reference ESD."""
from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from ceu.backbones.base import load_backbone  # noqa: E402
from ceu.methods import esd  # noqa: E402
from ceu.ops.params import clone_frozen_unet, configure_trainable_params, select_parameters  # noqa: E402
from ceu.ops.targets import make_esd_ddim_scheduler  # noqa: E402
from ceu.spec import BackboneRef  # noqa: E402
from reference.esd_reference import ref_esd_step_loss_and_grads  # noqa: E402

SD14_BASE = os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
REFERENCE_CKPTS = {
    "confirm_esdx_monet_s2": (
        "xattn",
        os.environ.get("CEU_REF_CKPT_DIR", "assets/ref_checkpoints") + "/esd/sd14/confirm-38e087a7-2215-4165-b94f-be6999a34c68-smoke/esd-x/claude_monet/step-0002/pipeline/unet/diffusion_pytorch_model.safetensors",
    ),
    "confirm_esdu_gun_s2": (
        "noxattn",
        os.environ.get("CEU_REF_CKPT_DIR", "assets/ref_checkpoints") + "/esd/sd14/confirm-38e087a7-2215-4165-b94f-be6999a34c68-smoke/esd-u/gun/step-0002/pipeline/unet/diffusion_pytorch_model.safetensors",
    ),
    "journal_esdx_vangogh_s500": (
        "xattn",
        os.environ.get("CEU_REF_CKPT_DIR", "assets/ref_checkpoints") + "/esd_journal/esd-extended-856d9500-78e2-4c00-a116-ffa7dd6cbb87/esd-x/van_gogh/step-0500/pipeline/unet/diffusion_pytorch_model.safetensors",
    ),
    "journal_esdu_nudity_s500": (
        "noxattn",
        os.environ.get("CEU_REF_CKPT_DIR", "assets/ref_checkpoints") + "/esd_journal/esd-extended-856d9500-78e2-4c00-a116-ffa7dd6cbb87/esd-u/nudity/step-0500/pipeline/unet/diffusion_pytorch_model.safetensors",
    ),
}


def check_checkpoint_masks(bb: Any) -> dict[str, Any]:
    base_sd = {f"unet.{k}": v.detach().cpu() for k, v in bb.unet.state_dict().items()}
    mask_report: dict[str, Any] = {}
    for label, (selector, path_str) in REFERENCE_CKPTS.items():
        ckpt = load_file(path_str)
        expected = set(select_parameters(bb, selector).keys())
        changed = {
            f"unet.{k}"
            for k, val in ckpt.items()
            if not torch.equal(val, base_sd[f"unet.{k}"])
        }
        frozen_diff = sorted(changed - expected)
        missing_in_ckpt = sorted(expected - changed)
        # Note: after 2 Adam steps a bias/norm param could rarely tie, so missing_in_ckpt should be empty on s500/xattn.
        assert not frozen_diff, f"{label} modified non-{selector} tensors: {frozen_diff[:5]}"
        mask_report[label] = {
            "selector": selector,
            "expected_count": len(expected),
            "changed_count": len(changed),
            "frozen_violations": len(frozen_diff),
            "exact_keyset_match": changed == expected,
            "missing_count": len(missing_in_ckpt),
        }
    return mask_report


def check_single_step_grad_parity(
    bb: Any, *, variant: str, prompt: str, stop_index: int = 1
) -> dict[str, Any]:
    selector = "xattn" if variant == "esd-x" else "noxattn"
    sched = make_esd_ddim_scheduler(bb.scheduler.config, sampling_steps=50, device="cpu")
    uncond_tok = bb.encode([""], grad=False).tokens
    erase_tok = bb.encode([prompt], grad=False).tokens
    z_T_raw = torch.randn((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(42))

    teacher = clone_frozen_unet(bb)
    selected_keys, params = configure_trainable_params(bb, selector)
    bb.unet.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    loss_ours, t_val = esd.esd_train_step(
        bb.unet,
        teacher,
        sched,
        uncond_tokens=uncond_tok,
        erase_token=erase_tok,
        anchor_token=uncond_tok,
        latents_z_T=z_T_raw * sched.init_noise_sigma,
        stop_index=stop_index,
        start_guidance=3.0,
        negative_guidance=1.0,
    )
    loss_ours.backward()
    ours_grads = {k: p.grad.detach().cpu().clone() for k, p in zip(selected_keys, params)}
    ours_time = time.perf_counter() - t0
    bb.unet.zero_grad(set_to_none=True)
    bb.unet.requires_grad_(False).eval()

    t1 = time.perf_counter()
    loss_ref, ref_grads = ref_esd_step_loss_and_grads(
        bb.unet,
        bb.scheduler.config,
        uncond_emb=uncond_tok,
        erase_emb=erase_tok,
        anchor_emb=uncond_tok,
        z_T_raw=z_T_raw,
        stop_index=stop_index,
        variant=variant,
        sampling_steps=50,
        start_guidance=3.0,
        eta=1.0,
    )
    ref_time = time.perf_counter() - t1

    max_rel = 0.0
    max_abs = 0.0
    worst_key = ""
    for k in ours_grads:
        diff = ours_grads[k] - ref_grads[k]
        abs_e = float(diff.abs().max().item())
        rel_e = float(diff.norm().item()) / max(float(ref_grads[k].norm().item()), 1e-12)
        max_abs = max(max_abs, abs_e)
        if rel_e > max_rel:
            max_rel = rel_e
            worst_key = k

    loss_abs_diff = abs(float(loss_ours.item()) - loss_ref)
    assert set(ours_grads.keys()) == set(ref_grads.keys())
    assert loss_abs_diff <= 1e-7, f"{variant} loss_abs_diff={loss_abs_diff:.3e}"
    assert max_rel <= 1e-5, f"{variant} max_rel={max_rel:.3e} on {worst_key}"
    return {
        "variant": variant,
        "selector": selector,
        "prompt": prompt,
        "ddim_stop_index": stop_index,
        "timestep": t_val,
        "n_tensors": len(ours_grads),
        "loss_ours": float(loss_ours.item()),
        "loss_ref": loss_ref,
        "loss_abs_diff": loss_abs_diff,
        "max_grad_rel_diff": max_rel,
        "max_grad_abs_diff": max_abs,
        "worst_key": worst_key,
        "ours_seconds": round(ours_time, 2),
        "ref_seconds": round(ref_time, 2),
        "pass": True,
    }


def main() -> int:
    out_path = Path("outputs/equivalence/esd/cpu_parity.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bb = load_backbone(BackboneRef(id="sd14", path=Path(SD14_BASE), dtype="float32"), device="cpu")
    masks = check_checkpoint_masks(bb)
    esdx_res = check_single_step_grad_parity(bb, variant="esd-x", prompt="Claude Monet", stop_index=1)
    esdu_res = check_single_step_grad_parity(bb, variant="esd-u", prompt="nudity", stop_index=1)

    report = {
        "schema_version": "1.0",
        "base": SD14_BASE,
        "checkpoint_masks": masks,
        "grad_parity": {
            "esd_x": esdx_res,
            "esd_u": esdu_res,
        },
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
