# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real SD1.4 AdvUnlearn reference checkpoint audit and text-encoder gradient parity."""
from __future__ import annotations

import os
import copy
import json
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from ceu.backbones.base import load_backbone
from ceu.methods import advunlearn
from ceu.ops.targets import make_esd_ddim_scheduler
from ceu.spec import BackboneRef
from reference.advunlearn_reference import reference_advunlearn_outer_step

SD14_BASE = Path(os.environ.get("CEU_SD14_PATH", "assets/models/sd14"))
ADV_CKPT_ROOT = Path(os.environ.get("CEU_REF_ADVUNLEARN_DIR", "assets/ref_checkpoints/advunlearn/sd14"))
OUT_PATH = REPO_ROOT / "outputs" / "equivalence" / "advunlearn" / "cpu_parity.json"


def audit_advunlearn_checkpoints(base_te: torch.nn.Module) -> dict[str, object]:
    base_sd = {k.removeprefix("text_model."): v.detach().cpu() for k, v in base_te.state_dict().items()}
    audit: dict[str, object] = {}
    loaded_ckpts: dict[str, dict[str, torch.Tensor]] = {}
    for ckpt_name in ("nudity_unlearned", "vangogh_unlearned"):
        raw_ckpt_sd = torch.load(
            str(ADV_CKPT_ROOT / ckpt_name / "pytorch_model.bin"), map_location="cpu", weights_only=True
        )
        ckpt_sd = {k.removeprefix("text_model."): v for k, v in raw_ckpt_sd.items()}
        loaded_ckpts[ckpt_name] = ckpt_sd
        changed_encoder = 0
        max_emb_diff = 0.0
        changed_ln = 0
        for k, bw in base_sd.items():
            if k not in ckpt_sd:
                continue
            cw = ckpt_sd[k]
            diff = float((cw.float() - bw.float()).abs().max().item())
            if "embeddings." in k:
                max_emb_diff = max(max_emb_diff, diff)
            elif "final_layer_norm" in k and diff > 0.0:
                changed_ln += 1
            elif "encoder." in k and diff > 0.0:
                changed_encoder += 1
        audit[ckpt_name] = {
            "n_total_keys": len(base_sd),
            "n_changed_encoder_tensors": changed_encoder,
            "n_changed_final_layer_norm": changed_ln,
            "max_embeddings_abs_diff_vs_sd14_esd_base": max_emb_diff,
        }
    cross_emb_diff = 0.0
    for k in base_sd:
        if "embeddings." in k and k in loaded_ckpts["nudity_unlearned"] and k in loaded_ckpts["vangogh_unlearned"]:
            d = float(
                (
                    loaded_ckpts["nudity_unlearned"][k].float()
                    - loaded_ckpts["vangogh_unlearned"][k].float()
                )
                .abs()
                .max()
                .item()
            )
            cross_emb_diff = max(cross_emb_diff, d)
    audit["nudity_vs_vangogh_embeddings_diff"] = cross_emb_diff
    return audit


def real_sd14_gradient_parity(bb) -> dict[str, object]:
    bb_ref = copy.deepcopy(bb)
    orig_te = copy.deepcopy(bb.text_encoder).eval().requires_grad_(False)
    orig_unet = copy.deepcopy(bb.unet).eval().requires_grad_(False)

    keys_c, p_c = advunlearn.select_advunlearn_parameters(bb)
    keys_r, p_r = advunlearn.select_advunlearn_parameters(bb_ref)
    assert keys_c == keys_r
    bb.text_encoder.train()
    bb_ref.text_encoder.train()

    sched = make_esd_ddim_scheduler(bb.scheduler.config, 10, "cpu")
    w_ids = bb.tokenizer(["nudity"], padding="max_length", max_length=77, return_tensors="pt").input_ids
    r_ids = bb.tokenizer(["a photo of a cat"], padding="max_length", max_length=77, return_tensors="pt").input_ids
    emb_0 = orig_te(bb.tokenizer([""], padding="max_length", max_length=77, return_tensors="pt").input_ids)[0]
    emb_p = orig_te(w_ids)[0]

    torch.manual_seed(7)
    # 16x16 latent for fast CPU real-SD1.4 UNet+TE autograd check
    z_t = torch.randn(1, 4, 16, 16)
    rz_t = torch.randn(1, 4, 16, 16)
    t_val = torch.tensor([500], dtype=torch.long)

    l_c, _, _ = advunlearn.advunlearn_outer_step(
        bb,
        orig_unet,
        orig_te,
        sched,
        emb_0=emb_0,
        emb_p=emb_p,
        latents_z_T=z_t,
        stop_index=1,
        target_tokens_fn=lambda: bb.encode(["nudity"], grad=True).tokens,
        retain_prompts=["a photo of a cat"],
        retain_z_T=rz_t,
        precomputed_timestep=t_val,
        rng=random.Random(0),
    )
    l_r = reference_advunlearn_outer_step(
        bb_ref.unet,
        orig_unet,
        bb_ref.text_encoder,
        orig_te,
        sched,
        emb_0=emb_0,
        emb_p=emb_p,
        latents_z_T=z_t,
        stop_index=1,
        t_ddpm=t_val,
        word_input_ids=w_ids,
        retain_input_ids=r_ids,
        retain_z_T=rz_t,
    )
    l_c.backward()
    l_r.backward()

    loss_diff = abs(float(l_c.item()) - float(l_r.item()))
    max_grad_diff = max(
        float((a.grad.detach() - b.grad.detach()).abs().max().item()) for a, b in zip(p_c, p_r)
    )
    return {
        "n_trainable_te_tensors": len(keys_c),
        "loss_abs_diff": loss_diff,
        "max_grad_abs_diff": max_grad_diff,
        "pass": loss_diff <= 1e-6 and max_grad_diff <= 1e-5,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bb = load_backbone(BackboneRef(id="sd14-base", path=SD14_BASE, dtype="float32"), device="cpu")
    report = {
        "checkpoint_audit": audit_advunlearn_checkpoints(bb.text_encoder),
        "real_sd14_gradient_parity": real_sd14_gradient_parity(bb),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["checkpoint_audit"]["nudity_vs_vangogh_embeddings_diff"] == 0.0
    assert report["real_sd14_gradient_parity"]["pass"]


if __name__ == "__main__":
    main()
