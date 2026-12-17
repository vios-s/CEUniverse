# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real-weight SD1.4 structural & forward equivalence audit against 8 reference CPE checkpoints."""
from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from ceu.backbones.base import load_backbone
from ceu.methods.cpe import CPENetworkResAG
from ceu.ops.params import snapshot_parameters_cpu, summarize_parameter_edits
from ceu.spec import BackboneRef

BASE_SD14 = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
CPE_ROOT = Path(os.environ.get("CEU_REF_CPE_DIR", "assets/ref_checkpoints/cpe/sd14"))
OUT_PATH = Path(__file__).resolve().parents[2] / "outputs/equivalence/cpe/summary.json"

CONCEPTS = [
    "Andy-Warhol",
    "Mickey-Mouse",
    "Pablo-Picasso",
    "Superman",
    "Van-Gogh",
    "airplane",
    "bird",
    "dog",
]


def _ref_cpe_layer_forward(
    x: torch.Tensor,
    base_linear: torch.nn.Linear,
    sd: dict[str, torch.Tensor],
    prefix: str,
) -> torch.Tensor:
    """Reference forward matching erase-eval/utils_cpe.py:88 (wq-only gate projection)."""
    w_qs = sd["attention_gate.encoder_layer.slf_attn.attention_module1.w_qs.weight"]
    scaler = sd["attention_gate.encoder_layer.slf_attn.gate.scaler.weight"]
    b, t_len, d = x.shape
    wq = torch.einsum("btd,ndh->bnth", x, w_qs)
    attn_logits = torch.matmul(wq, wq.transpose(2, 3))  # n_head=1
    attn = F.softmax(attn_logits, dim=-1)
    e_agg = torch.einsum("bnst,btd->bnsd", attn, x)
    scale = torch.sigmoid(torch.einsum("ndi,bntd->bnti", scaler, e_agg))
    scale_val, max_ind = scale.max(dim=1, keepdim=True)
    one_hot = F.one_hot(max_ind[:, 0, :, 0], num_classes=w_qs.shape[0]).permute(0, 2, 1).unsqueeze(-1).to(x.dtype)
    edit_dir = (scale_val * one_hot * e_agg).sum(dim=1)

    w_down = sd[f"{prefix}.lora_down.weight"]
    w_up = sd[f"{prefix}.lora_up.weight"]
    alpha = float(sd[f"{prefix}.alpha"].item())
    rank = int(w_down.shape[2])
    down = torch.einsum("btd,btdh->bth", edit_dir, torch.einsum("ndh,bnti->btdh", w_down, one_hot))
    up = torch.einsum("bth,bthd->btd", down, torch.einsum("nhd,bnti->bthd", w_up, one_hot))
    return base_linear(x) + up * (alpha / float(rank))


def main() -> int:
    if not BASE_SD14.exists() or not CPE_ROOT.exists():
        print("Missing SD1.4 base model or reference CPE checkpoints.", file=sys.stderr)
        return 1

    bb = load_backbone(BackboneRef(id="sd14", path=BASE_SD14, dtype="float32"), device="cpu")
    snap = snapshot_parameters_cpu(bb)
    bb.unet.eval()
    net = CPENetworkResAG(
        bb.unet,
        rank=1,
        alpha=1.0,
        gate_rank=16,
        n_head=1,
        n_concepts=1,
    )

    results: list[dict] = []
    for slug in CONCEPTS:
        ckpt_path = CPE_ROOT / slug / "cpe" / "model_last.safetensors"
        sd = load_file(str(ckpt_path))
        t0 = time.perf_counter()

        with torch.no_grad():
            net.attention_gate.w_qs.copy_(sd["attention_gate.encoder_layer.slf_attn.attention_module1.w_qs.weight"])
            net.attention_gate.w_ks.copy_(sd["attention_gate.encoder_layer.slf_attn.attention_module1.w_ks.weight"])
            net.attention_gate.scaler.copy_(sd["attention_gate.encoder_layer.slf_attn.gate.scaler.weight"])
            mapped = 0
            for layer in net.layers:
                key_d = f"{layer.cpe_name}.lora_down.weight"
                key_u = f"{layer.cpe_name}.lora_up.weight"
                key_a = f"{layer.cpe_name}.alpha"
                assert key_d in sd and key_u in sd, f"Missing {layer.cpe_name} in {ckpt_path}"
                layer.lora_down.copy_(sd[key_d])
                layer.lora_up.copy_(sd[key_u])
                layer.scale = float(sd[key_a].item()) / float(layer.rank)
                mapped += 1

        prompt = f"a painting in the style of {slug.replace('-', ' ')}"
        enc = bb.encode([prompt], grad=False).tokens

        net.eval()
        net.attach()
        try:
            max_abs = 0.0
            min_cos = 1.0
            max_delta_norm = 0.0
            with torch.no_grad():
                for layer in net.layers:
                    out_ceu = layer._org_ref[0](enc)
                    # Temporarily call original linear via layer._org_forward
                    orig_fn = layer._org_ref[0].forward
                    try:
                        layer._org_ref[0].forward = layer._org_forward
                        base_out = layer._org_forward(enc)
                        out_ref = _ref_cpe_layer_forward(enc, layer._org_ref[0], sd, layer.cpe_name)
                    finally:
                        layer._org_ref[0].forward = orig_fn

                    diff = float((out_ceu - out_ref).abs().max().item())
                    max_abs = max(max_abs, diff)
                    d_ceu = (out_ceu - base_out).reshape(-1)
                    d_ref = (out_ref - base_out).reshape(-1)
                    n_ref = float(d_ref.norm().item())
                    max_delta_norm = max(max_delta_norm, n_ref)
                    if n_ref > 1e-8:
                        cos = float(F.cosine_similarity(d_ceu.unsqueeze(0), d_ref.unsqueeze(0)).item())
                        min_cos = min(min_cos, cos)
        finally:
            net.detach()

        edit_stats = summarize_parameter_edits(snap, bb, [])
        assert edit_stats["max_frozen_abs_diff"] == 0.0
        passed = (max_abs <= 1e-5) and (min_cos >= 0.99999) and (mapped == 32)
        row = {
            "concept": slug,
            "ckpt": str(ckpt_path),
            "mapped_layers": mapped,
            "n_tensors": len(sd),
            "max_abs_diff": round(max_abs, 9),
            "min_cos": round(min_cos, 8),
            "max_delta_norm": round(max_delta_norm, 6),
            "max_frozen_abs_diff": edit_stats["max_frozen_abs_diff"],
            "wall_s": round(time.perf_counter() - t0, 3),
            "status": "PASS" if passed else "FAIL",
        }
        results.append(row)
        print(json.dumps(row))
        assert passed, f"CPE equivalence failed on {slug}: {row}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"All {len(results)}/8 CPE equivalence checks PASSED -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
