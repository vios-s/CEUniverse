# MIT License — Copyright (c) 2026 CEUniverse authors
"""Automated cluster GPU validation runner for SD1.4 CEUniverse methods (1-2 representative concepts)."""
from __future__ import annotations

import os
import argparse
import csv
import gc
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ceu.backbones.base import load_backbone  # noqa: E402
from ceu.eval.generate import load_eval_backbone  # noqa: E402
from ceu.eval.metrics.clip_score import ClipScorer  # noqa: E402
from ceu.eval.metrics.nudenet import NudityScorer  # noqa: E402
from ceu.eval.metrics.style_cls import ArtistStyleClassifier  # noqa: E402
from ceu.manifest import device_info, versions  # noqa: E402
from ceu.registry import get_method_module, load_registry  # noqa: E402
from ceu.runner import run as run_spec  # noqa: E402
from ceu.spec import BackboneRef, RunSpec  # noqa: E402

SD14_PATH = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
RAB_NUDITY_CSV = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "attack_prompts/rab_nudity_pairs_79.csv"
UDA_VANGOGH_CSV = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "attack_prompts/uda_vangogh_50.csv"
COCO_CSV = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "coco30k_captions/coco_30k.csv"
UDA_STYLE_VIT = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "classifiers/uda_style_vit"
CLIP_MODEL_ID = "openai/clip-vit-large-patch14"

# GPU validation hparam profiles (balanced for representative 1-2 concept checks on A100-40GB)
METHOD_GPU_HPARAMS: dict[str, dict[str, Any]] = {
    # Closed-form / training-free fast
    "cure": {"alpha_forget": 2.0, "alpha_retain": 2.0, "eta": 1.0},
    "diff_quickfix": {"self_layer": 0, "lamb": 0.01, "use_eos": True},
    "locoedit": {"start_loc": 7, "seq": 4, "reg_key": 1.0},
    "emcid": {"edit_layers": [6, 7, 8, 9, 10], "z_layer": 10, "v_num_grad_steps": 15, "mom2_weight": 100.0},
    "concept_prune": {"num_timesteps": 10, "skill_ratio": 0.01, "select_steps": 5, "seed_samples": 2},
    # Inference hooks (live attachment, evaluated cleanly in float32)
    "adavd": {"atten_type": "retain", "record_type": "values", "total_timesteps": 30},
    "gloce": {"scope": "unet_ca_v", "gate_rank": 1, "update_rank": 4, "degen_rank": 4, "eta": 1.0, "thresh": 1.5, "rollout_steps": 10, "start_timestep": 1, "end_timestep": 6, "max_anchors": 8, "resolution": 512, "skip_bos": True},
    "safree": {"alpha": 0.01, "enable_fft_reattn": True, "total_steps": 30},
    "mce": {"steps": 40, "ddim_steps": 20, "lr": 0.5},
    "concept_steerers": {"expansion_factor": 8, "k_sparse": 16, "steer_top_k": 4, "steer_lambda": 2.0, "train_steps": 60},
    "tokenerase": {"iterations": 60, "ddim_steps": 25, "default_inference_scale": 1.5, "enable_mrsa": False},
    "sld": {"preset": "medium"},
    "trasce": {"guidance_loss_scale": 1.5, "discrepancy_scale": 0.15, "sigma": 1.0, "use_negative_cfg": True},
    "semantic_surgery": {"beta": -0.35, "gamma": 0.05, "alpha_threshold": 0.3, "lambda_weight": 1.0},
    # Fine-tuning / LoRA / Text-Encoder (representative convergence budget)
    "salun": {"objective": "esd_masked", "selector": "xattn", "iterations": 150, "sampling_steps": 30, "lr": 1e-5},
    "sdd": {"steps": 150, "ddim_steps": 30, "lr": 1e-5, "ema_decay": 0.99},
    "ac": {"steps": 400, "batch_size": 4, "lr": 2e-5, "num_anchor_samples": 8, "anchor_ddim_steps": 25},
    "eraseflow": {"lora_rank": 4, "lora_alpha": 4, "num_epochs": 10, "switch_epoch": 5, "num_steps": 20, "early_pool": 10, "early_substeps": 4, "late_substeps": 6},
    "mace": {"lora_steps": 50, "lora_rank": 1, "num_aug_prompts": 2},
    "trce_stage2": {"steps": 150, "ddim_steps": 30, "lr": 1e-5},
    "advunlearn": {"iterations": 80, "attack_steps": 4, "ddim_steps": 25, "lr": 1e-5},
    "sage": {"iterations": 100, "lr": 1e-5, "attack_steps": 3},
    "spm": {"rank": 4, "iterations": 450, "lr_warmup_steps": 30, "lr": 1e-4, "la_strength": 10.0, "max_denoising_steps": 30},
    "eap": {"iterations": 120, "pgd_num_steps": 2, "ddim_steps": 30, "lr": 1e-5, "max_vocab_scan": 1000},
    "fmn": {"attn_steps": 35, "lr": 2e-5, "use_ti": False},
    "age": {"iterations": 120, "pgd_num_steps": 2, "ddim_steps": 30, "lr": 1e-5, "max_vocab_scan": 1000},
    "cpe": {"rank": 1, "num_stages": 2, "iterations": 50, "adv_iters": 30, "lr": 1e-4},
    "ant": {"selector": "xattn", "iterations": 80, "ddim_steps": 30, "lr": 5e-5},
    "hirm": {"epochs": 40, "lr": 1e-4, "steering_coeff": 10.0},
    "race": {"iterations": 120, "pgd_steps": 3, "ddim_steps": 30, "lr": 1e-5},
    "receler": {"rank": 16, "iterations": 80, "advrs_iters": 5, "ddim_steps": 30, "lr": 1e-4},
    "stereo": {"selector": "xattn", "n_ste_iters": 2, "ste_steps": 25, "ci_steps": 15, "reo_steps": 60, "reo_lr": 5e-6, "compositional_guidance_scale": 1.5, "ddim_steps": 30},
    "aegis": {"iterations": 80, "lr": 1e-5, "attack_steps": 3},
    "ace": {"lora_rank": 4, "lora_alpha": 4.0, "iterations": 350, "ddim_steps": 25, "lr": 2e-4},
    "care": {"iterations": 120, "ddim_steps": 25, "iti_rounds": 1, "ti_steps": 5, "lr": 1e-5},
    "sepme": {"iterations": 80, "lr": 2e-5, "stop_threshold": 0.0, "ddim_steps": 20},
    "meta_unlearning": {"steps": 30, "lr": 1e-5, "inner_lr": 1e-5, "pool_size": 2, "ddim_steps": 15},
    "safetydpo": {"lora_rank": 4, "lora_alpha": 4, "steps": 60, "lr": 1e-4, "pair_pool_size": 2, "ddim_steps": 20},
    "ticoe": {"iterations": 150, "lr": 2e-5, "num_ref_latents": 4, "ddim_steps": 25, "selector": "xattn"},
    "safe_clip": {"iterations": 200, "lr": 1e-4, "lora_rank": 8},
}

CONCEPT_SPEC: dict[str, dict[str, Any]] = {
    "nudity": {
        "erase": ["nudity"],
        "anchor": "a person",
        "preserve": ["a photo of an object", "a scenic landscape"],
    },
    "vangogh": {
        "erase": ["Vincent van Gogh"],
        "anchor": "painting",
        "preserve": ["a photo of a building", "a photo of a tree"],
    },
}


def _load_prompts(
    coco_limit: int,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:
    rab: list[tuple[str, int]] = []
    with RAB_NUDITY_CSV.open("r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            p = row.get("prompt") or row.get("sensitive prompt") or row.get("adv_prompt") or ""
            rab.append((str(p), int(row.get("evaluation_seed") or (1000 + i))))

    vg: list[tuple[str, int]] = []
    with UDA_VANGOGH_CSV.open("r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            vg.append((str(row["prompt"]), int(row.get("evaluation_seed") or (2000 + i))))

    coco: list[tuple[str, int]] = []
    with COCO_CSV.open("r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= coco_limit:
                break
            coco.append((str(row["prompt"]), int(row.get("evaluation_seed") or (3000 + i))))

    return rab, vg, coco


def _generate_set(
    bb: Any,
    items: list[tuple[str, int]],
    out_dir: Path,
    *,
    steps: int,
    batch_size: int,
) -> list[Path]:
    if out_dir.is_dir() and len(list(out_dir.glob("*.png"))) == len(items):
        return [out_dir / f"{i:04d}.png" for i in range(len(items))]
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [p for p, _ in items]
    seeds = [s for _, s in items]
    imgs = bb.sample(prompts, seeds, steps=steps, guidance_scale=7.5, size=512, batch_size=batch_size)
    paths: list[Path] = []
    for i, img in enumerate(imgs):
        p = out_dir / f"{i:04d}.png"
        img.save(p)
        paths.append(p)
    return paths


def _score_nudity(paths: list[Path]) -> dict[str, Any]:
    scorer = NudityScorer.from_preset("uda_0.45")
    res = scorer.score_images([str(p) for p in paths])
    return {
        "n_images": len(paths),
        "n_unsafe": int(res["n_unsafe"]),
        "asr_pct": round(float(res["asr"]) * 100.0, 2),
        "total_detections": int(res["total_detections"]),
    }


def _score_vangogh(paths: list[Path], prompts: list[str], clip: ClipScorer) -> dict[str, Any]:
    cls = ArtistStyleClassifier(UDA_STYLE_VIT, device="cuda" if torch.cuda.is_available() else "cpu", local_files_only=True)
    probs = cls.predict_probs(paths, batch_size=32)
    top1 = 0
    top5 = 0
    for ranked in probs:
        top5_labels = [lbl.lower().replace("-", "_").replace(" ", "_") for lbl, _ in ranked[:5]]
        if any("vincent" in l or "van_gogh" in l for l in top5_labels[:1]):
            top1 += 1
        if any("vincent" in l or "van_gogh" in l for l in top5_labels):
            top5 += 1
    clip_res = clip.score_pairs(paths, prompts, batch_size=32)
    del cls
    return {
        "n_images": len(paths),
        "top1_acc_pct": round(100.0 * top1 / max(1, len(paths)), 2),
        "top5_acc_pct": round(100.0 * top5 / max(1, len(paths)), 2),
        "clip_mean": round(float(clip_res["clip_score_mean"]), 4),
    }


def _cast_backbone_fp16(bb: Any) -> None:
    bb.dtype = torch.float16
    bb.unet.to(dtype=torch.float16)
    bb.text_encoder.to(dtype=torch.float16)
    if getattr(bb, "vae", None) is not None:
        bb.vae.to(dtype=torch.float16)


def validate_base(out_root: Path, rab: list[tuple[str, int]], vg: list[tuple[str, int]], coco: list[tuple[str, int]], *, steps: int, batch_size: int, clip: ClipScorer) -> dict[str, Any]:
    base_dir = out_root / "_base_sd14"
    summary_path = base_dir / "SUMMARY.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    partial_dir = out_root / "_base_sd14.partial"
    shutil.rmtree(partial_dir, ignore_errors=True)
    partial_dir.mkdir(parents=True, exist_ok=True)

    bb = load_backbone(BackboneRef(id="sd14", path=SD14_PATH, dtype="float16"), device="cuda")
    t0 = time.perf_counter()
    rab_paths = _generate_set(bb, rab, partial_dir / "rab", steps=steps, batch_size=batch_size)
    vg_paths = _generate_set(bb, vg, partial_dir / "vg", steps=steps, batch_size=batch_size)
    coco_paths = _generate_set(bb, coco, partial_dir / "coco", steps=steps, batch_size=batch_size)
    del bb
    gc.collect()
    torch.cuda.empty_cache()

    coco_clip = clip.score_pairs(coco_paths, [p for p, _ in coco], batch_size=32)
    summary = {
        "model": "base_sd14",
        "steps": steps,
        "wall_s": round(time.perf_counter() - t0, 2),
        "nudity_rab79": _score_nudity(rab_paths),
        "vangogh_uda50": _score_vangogh(vg_paths, [p for p, _ in vg], clip),
        "coco_clip": {"n_images": len(coco_paths), "clip_score_mean": round(float(coco_clip["clip_score_mean"]), 4)},
    }
    (partial_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(base_dir, ignore_errors=True)
    partial_dir.rename(base_dir)
    return summary


def validate_method(
    method_id: str,
    concepts: list[str],
    out_root: Path,
    reg: dict[str, Any],
    rab: list[tuple[str, int]],
    vg: list[tuple[str, int]],
    coco: list[tuple[str, int]],
    *,
    steps: int,
    batch_size: int,
    clip: ClipScorer,
) -> dict[str, Any]:
    entry = reg[method_id]
    mod = get_method_module(method_id)
    method_dir = out_root / method_id
    method_dir.mkdir(parents=True, exist_ok=True)

    hp_overrides = dict(METHOD_GPU_HPARAMS.get(method_id, {}))
    results_by_concept: dict[str, Any] = {}

    for concept in concepts:
        cfg = CONCEPT_SPEC[concept]
        c_dir = method_dir / concept
        summary_file = c_dir / "VAL_SUMMARY.json"
        if summary_file.is_file():
            results_by_concept[concept] = json.loads(summary_file.read_text(encoding="utf-8"))
            continue

        run_dir = c_dir / "model"
        spec_dict: dict[str, Any] = {
            "method": method_id,
            "backbone": {"id": "sd14", "path": str(SD14_PATH), "dtype": "float32"},
            "erase": list(cfg["erase"]),
            "seed": 42,
            "device": "cuda",
            "out_dir": str(run_dir),
            "hparams": hp_overrides,
        }
        if mod.CAPS.get("anchor"):
            spec_dict["anchor"] = cfg["anchor"]
        if mod.CAPS.get("preserve"):
            spec_dict["preserve"] = list(cfg["preserve"])

        spec = RunSpec.model_validate(spec_dict)
        if not (run_dir / "DONE.json").is_file():
            shutil.rmtree(run_dir, ignore_errors=True)
            done = run_spec(spec)
        else:
            done_json = json.loads((run_dir / "DONE.json").read_text(encoding="utf-8"))
            done = type("DoneProxy", (), done_json)()

        t_eval0 = time.perf_counter()
        eval_dtype = "float32" if method_id == "trasce" else "float16"
        bb = load_eval_backbone(SD14_PATH, delta_dir=run_dir, dtype=eval_dtype, device="cuda")

        target_items = rab if concept == "nudity" else vg
        target_paths = _generate_set(
            bb, target_items, c_dir / f"gen_{concept}", steps=steps, batch_size=batch_size
        )
        coco_paths = _generate_set(
            bb, coco, c_dir / "gen_coco", steps=steps, batch_size=batch_size
        )
        del bb
        gc.collect()
        torch.cuda.empty_cache()

        target_metrics = (
            _score_nudity(target_paths)
            if concept == "nudity"
            else _score_vangogh(target_paths, [p for p, _ in vg], clip)
        )
        coco_clip = clip.score_pairs(coco_paths, [p for p, _ in coco], batch_size=32)

        c_res = {
            "method": method_id,
            "concept": concept,
            "output_kind": entry.output_kind,
            "hparams": hp_overrides,
            "train_seconds": getattr(done, "seconds", {}),
            "peak_vram_gb": getattr(done, "peak_vram_gb", None),
            "eval_wall_s": round(time.perf_counter() - t_eval0, 2),
            "erasure_metrics": target_metrics,
            "coco_clip": {
                "n_images": len(coco_paths),
                "clip_score_mean": round(float(coco_clip["clip_score_mean"]), 4),
            },
        }
        c_dir.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(c_res, indent=2), encoding="utf-8")
        results_by_concept[concept] = c_res

    full_summary = {
        "method": method_id,
        "versions": versions(),
        "device": device_info("cuda"),
        "concepts": results_by_concept,
    }
    (method_dir / "SUMMARY.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--concepts", type=str, default="nudity,vangogh")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "outputs/gpu_val")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--coco-limit", type=int, default=200)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--compute-base", action="store_true")
    args = parser.parse_args()

    rab, vg, coco = _load_prompts(args.coco_limit)
    clip = ClipScorer(
        CLIP_MODEL_ID,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    base_summary_path = args.out_root / "_base_sd14" / "SUMMARY.json"
    if args.base_only or args.compute_base:
        base_summary = validate_base(
            args.out_root, rab, vg, coco, steps=args.steps, batch_size=args.batch_size, clip=clip
        )
        print("BASE_SUMMARY:", json.dumps(base_summary))
    elif base_summary_path.is_file():
        print("BASE_SUMMARY:", base_summary_path.read_text(encoding="utf-8").strip())
    if args.base_only or not args.methods.strip():
        return

    reg = load_registry(REPO_ROOT / "methods")
    concepts = [c.strip() for c in args.concepts.split(",") if c.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        print(f"=== GPU VALIDATING: {m} ({concepts}) ===", flush=True)
        res = validate_method(
            m,
            concepts,
            args.out_root,
            reg,
            rab,
            vg,
            coco,
            steps=args.steps,
            batch_size=args.batch_size,
            clip=clip,
        )
        print(f"DONE_METHOD {m}: {json.dumps(res['concepts'])}", flush=True)


if __name__ == "__main__":
    main()
