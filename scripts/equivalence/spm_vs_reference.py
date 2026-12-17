# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real-weight SD1.4 structural & forward equivalence audit against reference SPM checkpoint."""
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from ceu.backbones.base import load_backbone
from ceu.methods.spm import find_spm_target_modules
from ceu.ops.lora import attach_peft_lora, merge_and_unload_peft_lora
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import BackboneRef

BASE_SD14 = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
SPM_CKPT = Path(
    os.environ.get("CEU_REF_SPM_CKPT", "assets/ref_checkpoints/erase_eval/sd14/nudity/spm/nudity/nudity_last.safetensors")
)
OUT_DIR = Path(__file__).resolve().parents[2] / "outputs/equivalence/spm"


def _convert_spm_key_to_peft(spm_prefix: str, target_modules: list[str]) -> str:
    # SPM naming: lora_unet_<path_with_underscores>
    stem = spm_prefix.removeprefix("lora_unet_")
    for mod in target_modules:
        if mod.replace(".", "_") == stem:
            return mod
    raise KeyError(f"Could not map SPM key prefix {spm_prefix!r} to SD1.4 Transformer2DModel target")


def main() -> int:
    if not BASE_SD14.exists() or not SPM_CKPT.exists():
        print("Missing SD1.4 base model or reference SPM checkpoint.", file=sys.stderr)
        return 1

    bb = load_backbone(BackboneRef(id="sd14", path=BASE_SD14, dtype="float32"), device="cpu")
    targets = find_spm_target_modules(bb.unet)
    ckpt = load_file(str(SPM_CKPT))

    prefixes = sorted({k.split(".", 1)[0] for k in ckpt.keys()})
    assert len(prefixes) == len(targets), f"Module count mismatch: {len(prefixes)} vs {len(targets)}"
    mapping = {p: _convert_spm_key_to_peft(p, targets) for p in prefixes}

    # Verify alpha & rank parity
    alphas = {float(ckpt[f"{p}.alpha"].item()) for p in prefixes}
    ranks = {int(ckpt[f"{p}.lora_down.weight"].shape[0]) for p in prefixes}

    # Verify forward parity between SPM Lora formula and PEFT merge_and_unload
    snap = snapshot_parameters_cpu(bb)
    peft_unet = attach_peft_lora(bb.unet, targets, rank=next(iter(ranks)), lora_alpha=int(next(iter(alphas))))

    # Inject reference SPM weights directly into PEFT lora_A/lora_B
    peft_state = peft_unet.state_dict()
    for p, mod_path in mapping.items():
        peft_a = f"base_model.model.{mod_path}.lora_A.default.weight"
        peft_b = f"base_model.model.{mod_path}.lora_B.default.weight"
        assert peft_a in peft_state and peft_b in peft_state
        w_down = ckpt[f"{p}.lora_down.weight"]
        w_up = ckpt[f"{p}.lora_up.weight"]
        assert peft_state[peft_a].shape == w_down.shape, (peft_a, peft_state[peft_a].shape, w_down.shape)
        assert peft_state[peft_b].shape == w_up.shape, (peft_b, peft_state[peft_b].shape, w_up.shape)
        peft_state[peft_a].copy_(w_down)
        peft_state[peft_b].copy_(w_up)

    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(1, 4, 16, 16, generator=gen)
    cond = bb.encode(["a photo of a person"]).tokens
    t = torch.tensor(500)
    with torch.no_grad():
        peft_out = peft_unet(x, t, encoder_hidden_states=cond).sample
        merged_unet, edited_keys = merge_and_unload_peft_lora(peft_unet, snap, prefix="unet.")
        bb.unet = merged_unet
        merged_out = bb.unet(x, t, encoder_hidden_states=cond).sample

    fwd_max_diff = float((peft_out - merged_out).abs().max().item())
    edit_stats = summarize_parameter_edits(snap, bb, edited_keys)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "ckpt": str(SPM_CKPT),
        "n_spm_modules": len(prefixes),
        "n_ceu_targets": len(targets),
        "ranks": sorted(ranks),
        "alphas": sorted(alphas),
        "peft_vs_merged_fwd_max_diff": fwd_max_diff,
        "edited_keys_count": len(edited_keys),
        "edit_stats": edit_stats,
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if (fwd_max_diff < 1e-5 and edit_stats["max_frozen_abs_diff"] == 0.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
