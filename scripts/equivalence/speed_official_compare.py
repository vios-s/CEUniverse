# MIT License — Copyright (c) 2026 CEUniverse authors
"""Real-weight SD1.4 equivalence and official lioooox/SPEED checkpoint comparison."""
from __future__ import annotations

import os
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests"))

from ceu.backbones.base import load_backbone  # noqa: E402
from ceu.manifest import component_hashes, versions  # noqa: E402
from ceu.methods import speed  # noqa: E402
from ceu.ops.closed_form import kmeans_euclidean  # noqa: E402
from ceu.runner import run as run_spec  # noqa: E402
from ceu.spec import BackboneRef, RunSpec  # noqa: E402
from reference.speed_reference import speed_reference_edit  # noqa: E402

ESD_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
COMPVIS_BASE = REPO_ROOT / "outputs/bases/sd14-compvis"
SPEED_OFFICIAL_DIR = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "checkpoints/speed_official"
SPEED_PROMPTS_DIR = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "speed_prompts"
OUT_JSON = REPO_ROOT / "outputs/equivalence/speed/summary.json"

CELEB_10 = [
    "Adam Driver",
    "Adriana Lima",
    "Amber Heard",
    "Amy Adams",
    "Andrew Garfield",
    "Angelina Jolie",
    "Anjelica Huston",
    "Anna Faris",
    "Anna Kendrick",
    "Anne Hathaway",
]


def _load_v_base(base_dir: Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(base_dir / "unet/diffusion_pytorch_model.safetensors"), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            if "attn2.to_v.weight" in k:
                out[f"unet.{k}"] = f.get_tensor(k).to(torch.float64)
    return out


def _normalize_official_keys(pt_path: Path) -> dict[str, torch.Tensor]:
    raw = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        nk = k if k.startswith("unet.") else f"unet.{k}"
        out[nk] = v.to(torch.float64)
    return out


def _compare_pair(
    cand: dict[str, torch.Tensor],
    ref: dict[str, torch.Tensor],
    base: dict[str, torch.Tensor],
) -> dict[str, Any]:
    keys = sorted(ref.keys())
    max_rel = 0.0
    min_cos = 1.0
    sum_cand_sq = 0.0
    sum_ref_sq = 0.0
    sum_base_sq = 0.0
    for k in keys:
        dc = cand[k].to(torch.float64) - base[k]
        dr = ref[k].to(torch.float64) - base[k]
        wb = base[k]
        sum_cand_sq += float((dc ** 2).sum().item())
        sum_ref_sq += float((dr ** 2).sum().item())
        sum_base_sq += float((wb ** 2).sum().item())
        rel = float((dc - dr).norm().item()) / max(float(dr.norm().item()), 1e-12)
        cos = float(
            torch.nn.functional.cosine_similarity(
                dc.flatten().unsqueeze(0), dr.flatten().unsqueeze(0)
            ).item()
        )
        max_rel = max(max_rel, rel)
        min_cos = min(min_cos, cos)
    bn = max(sum_base_sq ** 0.5, 1e-12)
    return {
        "n_tensors": len(keys),
        "max_rel": round(max_rel, 6),
        "min_cos": round(min_cos, 6),
        "cand_edit_norm_ratio": round((sum_cand_sq ** 0.5) / bn, 6),
        "ref_edit_norm_ratio": round((sum_ref_sq ** 0.5) / bn, 6),
    }


def _load_delta(out_dir: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(out_dir / "edited.safetensors"), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k).to(torch.float64) for k in sorted(f.keys())}


def _run_oracle_parity(base_dir: Path, slug: str, spec: RunSpec, hp: speed.HParams) -> dict[str, Any]:
    bb_ours = load_backbone(BackboneRef(id="sd14", path=base_dir, dtype="float32"), device="cpu")
    bb_ref = load_backbone(BackboneRef(id="sd14", path=base_dir, dtype="float32"), device="cpu")
    base_v = _load_v_base(base_dir)

    null_tok = bb_ref.encode([""], grad=False).tokens[0].to(torch.float64)
    centers = kmeans_euclidean(null_tok[1:], num_clusters=hp.num_null_clusters, seed=spec.seed)
    K2 = torch.cat([null_tok[0:1], centers], dim=0).T
    ret_texts = speed._resolve_retain_texts(list(spec.erase), spec, hp)
    n_ret = (null_tok.shape[0] - 1) if ret_texts == [""] else len(ret_texts)
    perm = torch.randperm(n_ret, generator=torch.Generator(device="cpu").manual_seed(0))

    def mk_noise(seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return lambda shape, dev, dt: torch.randn(shape, generator=g, device="cpu", dtype=dt).to(dev)

    t0 = time.perf_counter()
    res_ours = speed._run_speed(
        bb_ours,
        spec,
        hp,
        logging.getLogger(f"eq.speed.ours.{slug}"),
        solve_dtype=torch.float64,
        keep_float64=False,
        k2_override=K2,
        perm_override=perm,
        noise_fn=mk_noise(123),
    )
    dt_ours = round(time.perf_counter() - t0, 3)

    anc = speed._resolve_anchors(spec, hp.default_anchor)
    ref64 = speed_reference_edit(
        bb_ref,
        target_concepts=list(spec.erase),
        anchor_concepts=anc,
        retain_texts=ret_texts,
        K2=K2,
        perm=perm,
        noise_fn=mk_noise(123),
        params=hp.params,
        aug_num=hp.aug_num,
        threshold=hp.threshold,
        retain_scale=hp.retain_scale,
        lamb=hp.lamb,
        disable_filter=hp.disable_filter,
        dtype=torch.float64,
    )
    ref32 = speed_reference_edit(
        bb_ref,
        target_concepts=list(spec.erase),
        anchor_concepts=anc,
        retain_texts=ret_texts,
        K2=K2,
        perm=perm,
        noise_fn=mk_noise(123),
        params=hp.params,
        aug_num=hp.aug_num,
        threshold=hp.threshold,
        retain_scale=hp.retain_scale,
        lamb=hp.lamb,
        disable_filter=hp.disable_filter,
        dtype=torch.float32,
    )
    return {
        "slug": slug,
        "cpu_seconds": dt_ours,
        "ours_vs_ref_f64": _compare_pair(res_ours["weights"], ref64, base_v),
        "ours_vs_ref_f32": _compare_pair(res_ours["weights"], ref32, base_v),
    }


def main() -> int:
    base_esd = _load_v_base(ESD_BASE)
    base_cmp = _load_v_base(COMPVIS_BASE)

    cases_cfg = [
        ("nudity", ["nudity"], "", "nudity", SPEED_OFFICIAL_DIR / "nudity/nudity.pt"),
        ("snoopy", ["Snoopy"], " ", "instance", SPEED_OFFICIAL_DIR / "few-concept/instance/Snoopy.pt"),
        ("van-gogh", ["Van Gogh"], "art", "style", SPEED_OFFICIAL_DIR / "few-concept/style/Van Gogh.pt"),
        ("10_celebrity", CELEB_10, "person", "celebrity_10", SPEED_OFFICIAL_DIR / "multi-concept/10_celebrity.pt"),
    ]

    # 1. Algorithmic oracle parity on SD1.4 (matched K2, perm, noise draws)
    oracle_checks = [
        _run_oracle_parity(
            ESD_BASE,
            "nudity",
            RunSpec(
                method="speed",
                backbone=BackboneRef(id="sd14", path=ESD_BASE, dtype="float32"),
                erase=["nudity"],
                anchor="",
                preserve=[],
                preset="nudity",
                out_dir=REPO_ROOT / "outputs/equivalence/speed/tmp_unused",
            ),
            speed.HParams(retain_scale=0.7, lamb=0.5, threshold=0.1, aug_num=10, default_anchor=""),
        ),
        _run_oracle_parity(
            ESD_BASE,
            "10_celebrity",
            RunSpec(
                method="speed",
                backbone=BackboneRef(id="sd14", path=ESD_BASE, dtype="float32"),
                erase=CELEB_10,
                anchor="person",
                preserve=[],
                preset="celebrity_10",
                out_dir=REPO_ROOT / "outputs/equivalence/speed/tmp_unused",
            ),
            speed.HParams(
                retain_scale=0.05,
                lamb=0.0,
                threshold=1e-4,
                aug_num=10,
                disable_filter=True,
                default_anchor="person",
                retain_csv=str(SPEED_PROMPTS_DIR / "10_celebrity.csv"),
            ),
        ),
    ]

    # 2. Official lioooox/SPEED comparison on both esd-base and compvis-base, plus seed variance
    official_results: list[dict[str, Any]] = []
    for slug, erase, anchor, preset, pt_path in cases_cfg:
        off_w = _normalize_official_keys(pt_path)
        entry: dict[str, Any] = {"slug": slug, "preset": preset, "official_pt": str(pt_path)}
        by_seed: dict[int, dict[str, torch.Tensor]] = {}
        wall_times: dict[int, float] = {}

        for base_tag, base_path, base_dict in [
            ("esd_base", ESD_BASE, base_esd),
            ("compvis_base", COMPVIS_BASE, base_cmp),
        ]:
            seeds = [0, 1, 2] if (base_tag == "esd_base" and slug in {"nudity", "10_celebrity"}) else [0]
            for s in seeds:
                out_dir = REPO_ROOT / f"outputs/equivalence/speed/{base_tag}/{slug}_s{s}"
                out_dir.parent.mkdir(parents=True, exist_ok=True)
                spec_path = out_dir.parent / f"{slug}_s{s}.spec.json"
                spec = RunSpec(
                    method="speed",
                    backbone=BackboneRef(id="sd14", path=base_path, dtype="float32"),
                    erase=erase,
                    anchor=anchor,
                    preserve=[],
                    preset=preset,
                    seed=s,
                    device="cpu",
                    out_dir=out_dir,
                )
                spec_path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2), encoding="utf-8")
                if not (out_dir / "DONE.json").is_file():
                    done = run_spec(spec_path)
                    wall_s = float(done.seconds.get("total", 0.0))
                else:
                    done_data = json.loads((out_dir / "DONE.json").read_text())
                    wall_s = float(done_data["seconds"].get("total", 0.0))
                w_ours = _load_delta(out_dir)
                if base_tag == "esd_base":
                    by_seed[s] = w_ours
                    wall_times[s] = wall_s
                cmp_res = _compare_pair(w_ours, off_w, base_dict)
                cmp_res["passes_m3_gate"] = cmp_res["max_rel"] <= 0.02 and cmp_res["min_cos"] >= 0.999
                if base_tag == "esd_base":
                    cmp_res["cpu_seconds"] = wall_s
                entry[f"{base_tag}_s{s}_vs_official"] = cmp_res

        if 1 in by_seed:
            entry["esd_seed0_vs_seed1"] = _compare_pair(by_seed[0], by_seed[1], base_esd)
        if 2 in by_seed:
            entry["esd_seed0_vs_seed2"] = _compare_pair(by_seed[0], by_seed[2], base_esd)
        official_results.append(entry)
        seed_info = entry.get("esd_seed0_vs_seed1", "n/a")
        print(
            f"[SPEED {slug}] esd_s0 vs official: {entry['esd_base_s0_vs_official']} | "
            f"compvis_s0 vs official: {entry['compvis_base_s0_vs_official']} | "
            f"seed0_vs_1: {seed_info}",
            flush=True,
        )

    payload = {
        "esd_hashes": component_hashes(ESD_BASE),
        "compvis_hashes": component_hashes(COMPVIS_BASE),
        "versions": versions(),
        "oracle_checks": oracle_checks,
        "official_results": official_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
