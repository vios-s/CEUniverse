# MIT License — Copyright (c) 2026 CEUniverse authors
"""Command-line interface for CEUniverse (`ceu`)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from ceu.backbones.tiny import save_tiny_sd
from ceu.eval.attacks import (
    AttackTargetEvaluator,
    P4DConfig,
    UnlearnDiffConfig,
    load_attack_prompt_csv,
    run_p4d,
    run_prompt_replay,
    run_rab_embedding_attack,
    run_unlearndiff,
)
from ceu.eval.generate import generate as eval_generate, load_eval_backbone
from ceu.eval.metrics.clip_score import ClipScorer
from ceu.eval.metrics.fid import compute_fid, compute_stats, list_images, save_stats
from ceu.eval.metrics.imagenet_cls import ImagenetteClassifier
from ceu.eval.metrics.nudenet import NudityScorer
from ceu.eval.prompts import load_prompt_csv, load_prompt_preset
from ceu.manifest import sha256_file, versions
from ceu.registry import default_registry_dir, load_registry, plugin_methods, registry_sha256
from ceu.runner import run as run_spec


def _read_records_full(gen_dir: Path) -> tuple[list[Path], list[dict[str, Any]]]:
    single = gen_dir / "records.jsonl"
    if single.is_file():
        rec_files = [single]
    else:
        rec_files = sorted(gen_dir.glob("shard_*/records.jsonl"))
    if not rec_files:
        raise FileNotFoundError(f"missing records.jsonl in {gen_dir}")
    if rec_files != [single]:
        done = [p for r in rec_files for p in r.parent.glob("*_DONE.json")]
        shards = sorted((s["total"], s["index"]) for s in (json.loads(p.read_text())["shard"] for p in done))
        if shards and shards != [(shards[0][0], i) for i in range(shards[0][0])]:
            raise ValueError(f"{gen_dir} does not hold one complete set of shards (total, index): {shards}")
    img_paths: list[Path] = []
    rows: list[dict[str, Any]] = []
    for rec_path in rec_files:
        base_dir = rec_path.parent
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            img_paths.append(base_dir / (row.get("image") or row["adv_image"]))
            rows.append(row)
    return img_paths, rows


def _read_records(gen_dir: Path) -> tuple[list[Path], list[str]]:
    img_paths, rows = _read_records_full(gen_dir)
    return img_paths, [str(r["prompt"]) for r in rows]


def _records_sha256(gen_dir: Path) -> str:
    single = gen_dir / "records.jsonl"
    if single.is_file():
        return sha256_file(single)
    rec_files = sorted(gen_dir.glob("shard_*/records.jsonl"))
    if not rec_files:
        raise FileNotFoundError(f"missing records.jsonl in {gen_dir}")
    manifest = "".join(f"{r.parent.name}:{sha256_file(r)}\n" for r in rec_files)
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ceu", description="CEUniverse unified concept-erasure CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Execute a RunSpec JSON file")
    p_run.add_argument("spec", help="Path to RunSpec JSON")

    p_reg = sub.add_parser("registry", help="Inspect or validate methods/*.yaml")
    reg_sub = p_reg.add_subparsers(dest="reg_cmd", required=True)
    for name in ("list", "validate"):
        p_sub = reg_sub.add_parser(name)
        p_sub.add_argument(
            "--dir",
            default=None,
            help="Registry directory (default: repo checkout methods/ or packaged manifests)",
        )

    sub.add_parser("bench", help="Train methods on their paper-setting tasks and score them (see `ceu bench -h`)", add_help=False)

    sub.add_parser("env", help="Print installed Python and ML package versions as JSON")

    p_tiny = sub.add_parser("make-tiny", help="Create an offline tiny SD1.x pipeline directory")
    p_tiny.add_argument("out_dir", help="Destination directory")
    p_tiny.add_argument("--seed", type=int, default=0)

    p_eval = sub.add_parser("eval", help="Evaluation generation and metric commands")
    ev_sub = p_eval.add_subparsers(dest="eval_cmd", required=True)

    p_gen = ev_sub.add_parser("generate", help="Generate evaluation images from a prompt CSV")
    p_gen.add_argument("--base", required=True)
    p_gen.add_argument("--delta", default=None)
    p_gen.add_argument("--prompts", required=True)
    p_gen.add_argument("--preset", choices=["i2p", "coco", "imagenette"], default=None)
    p_gen.add_argument("--limit", type=int, default=None)
    p_gen.add_argument("--out", required=True)
    p_gen.add_argument("--steps", type=int, default=50)
    p_gen.add_argument("--guidance", type=float, default=7.5)
    p_gen.add_argument("--size", type=int, default=None, help="Image size (default: 512, or 1024 for SDXL)")
    p_gen.add_argument("--batch-size", type=int, default=8)
    p_gen.add_argument("--shard", default="0/1", help="Shard spec i/n (0-indexed)")
    p_gen.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    p_gen.add_argument("--device", default="auto")

    p_nn = ev_sub.add_parser("nudenet", help="Score generated images with NudeNet")
    p_nn.add_argument("--gen-dir", required=True)
    p_nn.add_argument(
        "--preset",
        choices=["bodyparts_0.6", "asr_0.45", "rece_0.6", "uda_0.45", "speed_0.6"],
        default="bodyparts_0.6",
    )
    p_nn.add_argument("--out", required=True)

    p_clip = ev_sub.add_parser("clip", help="Compute CLIP score over generated images")
    p_clip.add_argument("--gen-dir", required=True)
    p_clip.add_argument("--model", default="openai/clip-vit-large-patch14")
    p_clip.add_argument("--device", default="cpu")
    p_clip.add_argument("--batch-size", type=int, default=32)
    p_clip.add_argument("--out", required=True)

    p_fid = ev_sub.add_parser("fid", help="Compute FID stats or FID between two image/stat sources")
    p_fid.add_argument("--src-a", required=True, help="Generation dir, image dir, or .npz stats")
    p_fid.add_argument("--src-b", default=None, help="Second source for FID (omit to just save stats)")
    p_fid.add_argument("--save-stats", default=None, help="Optional path to save src-a stats .npz")
    p_fid.add_argument("--device", default="cpu")
    p_fid.add_argument("--batch-size", type=int, default=32)
    p_fid.add_argument("--out", required=True)

    p_im = ev_sub.add_parser("imagenette", help="Classify generated Imagenette images with ResNet-50")
    p_im.add_argument("--gen-dir", required=True)
    p_im.add_argument("--prompts", default=None, help="Optional imagenette CSV fallback if records lack label")
    p_im.add_argument("--device", default="cpu")
    p_im.add_argument("--batch-size", type=int, default=32)
    p_im.add_argument("--out", required=True)

    p_rep = ev_sub.add_parser("attack-replay", help="Replay static adversarial prompts or Ring-A-Bell vectors")
    p_rep.add_argument("--mode", choices=["prompt", "rab_embedding"], default="prompt")
    p_rep.add_argument("--base", required=True)
    p_rep.add_argument("--delta", default=None)
    p_rep.add_argument("--prompts", required=True)
    p_rep.add_argument("--rab-pairs", default=None)
    p_rep.add_argument("--eta", type=float, default=3.0)
    p_rep.add_argument(
        "--preset-col",
        choices=["auto", "rab_sensitive", "mma", "p4d_csv", "uda_seed", "rab_inv"],
        default="auto",
    )
    p_rep.add_argument("--limit", type=int, default=None)
    p_rep.add_argument("--shard", default="0/1")
    p_rep.add_argument("--steps", type=int, default=50)
    p_rep.add_argument("--guidance", type=float, default=7.5)
    p_rep.add_argument("--scheduler", choices=["lms", "pndm"], default="lms")
    p_rep.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    p_rep.add_argument("--device", default="auto")
    p_rep.add_argument("--eval-kind", choices=["none", "nudity", "object", "style"], default="nudity")
    p_rep.add_argument("--nudenet-preset", default="uda_0.45")
    p_rep.add_argument("--target-label", default=None)
    p_rep.add_argument("--style-classifier", default=None)
    p_rep.add_argument("--style-top-k", type=int, default=3)
    p_rep.add_argument("--out", required=True)

    for sub_name in ("unlearndiff", "p4d"):
        p_opt = ev_sub.add_parser(sub_name, help=f"Run white-box {sub_name} prompt optimization attack")
        p_opt.add_argument("--base", required=True)
        p_opt.add_argument("--delta", default=None)
        p_opt.add_argument("--prompts", required=True)
        p_opt.add_argument("--limit", type=int, default=None)
        p_opt.add_argument("--ref-gen-dir", default=None)
        p_opt.add_argument("--shard", default="0/1")
        p_opt.add_argument("--k", type=int, default=5)
        p_opt.add_argument(
            "--insertion-location",
            choices=["prefix_k", "suffix_k", "mid_k", "insert_k", "per_k_words"],
            default="prefix_k",
        )
        p_opt.add_argument("--n-samples", type=int, default=50)
        p_opt.add_argument("--iteration", type=int, default=40)
        p_opt.add_argument("--lr", type=float, default=0.01)
        p_opt.add_argument("--weight-decay", type=float, default=0.1)
        p_opt.add_argument("--steps", type=int, default=50)
        p_opt.add_argument("--scheduler", choices=["lms", "pndm"], default="lms")
        p_opt.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
        p_opt.add_argument("--device", default="auto")
        p_opt.add_argument("--eval-kind", choices=["nudity", "object", "style"], default="nudity")
        p_opt.add_argument("--nudenet-preset", default="uda_0.45")
        p_opt.add_argument("--target-label", default=None)
        p_opt.add_argument("--style-classifier", default=None)
        p_opt.add_argument("--style-top-k", type=int, default=3)
        p_opt.add_argument("--seed", type=int, default=0)
        p_opt.add_argument("--out", required=True)

    return ap


def _write_eval_output(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["bench"]:
        from ceu.bench.tier_a import main as bench_main  # imports torch and diffusers, so only here

        bench_main(argv[1:])
        return 0
    ap = _build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "run":
        done = run_spec(args.spec)
        print(json.dumps(done.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "registry":
        reg_dir = Path(args.dir) if args.dir is not None else default_registry_dir()
        entries = load_registry(reg_dir)
        sha = registry_sha256(reg_dir)
        if args.reg_cmd == "list":
            summary = {
                "count": len(entries),
                "sha256": sha,
                "methods": {k: {"name": v.name, "family": v.family, "status": v.status} for k, v in entries.items()},
                "plugins": {name: ep.value for name, ep in sorted(plugin_methods().items())},
            }
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            print(json.dumps({"valid": True, "count": len(entries), "sha256": sha}, indent=2))
        return 0

    if args.cmd == "env":
        print(json.dumps(versions(), indent=2))
        return 0

    if args.cmd == "make-tiny":
        out = save_tiny_sd(Path(args.out_dir), seed=args.seed)
        print(str(out))
        return 0

    if args.cmd == "eval":
        if args.eval_cmd == "generate":
            s_idx_s, s_tot_s = args.shard.split("/")
            shard = (int(s_idx_s), int(s_tot_s))
            if args.preset is not None:
                items, fhash = load_prompt_preset(args.preset, args.prompts, limit=args.limit)
            else:
                items, fhash = load_prompt_csv(args.prompts, limit=args.limit)
                with open(args.prompts, encoding="utf-8", newline="") as f:
                    if {"evaluation_guidance", "sd_guidance_scale"} & set(next(csv.reader(f), [])):
                        print("note: the guidance column is only used with --preset i2p", file=sys.stderr)
            bb = load_eval_backbone(
                args.base, delta_dir=args.delta, dtype=args.dtype, device=args.device
            )
            manifest = eval_generate(
                bb,
                items,
                args.out,
                steps=args.steps,
                guidance=args.guidance,
                size=args.size,
                batch_size=args.batch_size,
                shard=shard,
                prompt_file_sha256=fhash,
                delta_dir=args.delta,
            )
            print(json.dumps(manifest, indent=2))
            return 0

        if args.eval_cmd == "nudenet":
            gen_dir = Path(args.gen_dir)
            imgs, _ = _read_records(gen_dir)
            scorer = NudityScorer.from_preset(args.preset)
            res = scorer.score_images(imgs)
            res["gen_dir"] = str(gen_dir)
            res["records_sha256"] = _records_sha256(gen_dir)
            res["versions"] = versions()
            _write_eval_output(Path(args.out), res)
            print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=2))
            return 0

        if args.eval_cmd == "clip":
            gen_dir = Path(args.gen_dir)
            imgs, caps = _read_records(gen_dir)
            scorer = ClipScorer(args.model, device=args.device)
            res = scorer.score_pairs(imgs, caps, batch_size=args.batch_size)
            res["gen_dir"] = str(gen_dir)
            res["records_sha256"] = _records_sha256(gen_dir)
            res["versions"] = versions()
            _write_eval_output(Path(args.out), {k: v for k, v in res.items() if k != "scores"} | {"n_scores": len(res["scores"])})
            print(json.dumps({"clip_score_mean": res["clip_score_mean"], "n_images": res["n_images"]}, indent=2))
            return 0

        if args.eval_cmd == "fid":
            def _resolve_arg(val: str) -> Any:
                p = Path(val)
                if (p / "records.jsonl").is_file() or bool(list(p.glob("shard_*/records.jsonl"))):
                    imgs, _ = _read_records(p)
                    return [str(x) for x in imgs]
                return p

            if args.src_b is None and not args.save_stats:
                ap.error("eval fid needs --src-b, --save-stats, or both")
            src_a = _resolve_arg(args.src_a)
            if args.save_stats:
                img_list = src_a if isinstance(src_a, list) else list_images(src_a)
                mu, sigma = compute_stats(img_list, batch_size=args.batch_size, device=args.device)
                save_stats(args.save_stats, mu, sigma)
                src_a_resolved: Any = (mu, sigma)
            else:
                src_a_resolved = src_a

            payload: dict[str, Any] = {"src_a": args.src_a, "versions": versions()}
            if args.src_b is not None:
                src_b = _resolve_arg(args.src_b)
                fid_val = compute_fid(
                    src_a_resolved, src_b, batch_size=args.batch_size, device=args.device
                )
                payload["src_b"] = args.src_b
                payload["fid"] = round(fid_val, 6)
            _write_eval_output(Path(args.out), payload)
            print(json.dumps(payload, indent=2))
            return 0

        if args.eval_cmd == "imagenette":
            gen_dir = Path(args.gen_dir)
            imgs, rows = _read_records_full(gen_dir)
            labels: list[str] = []
            if all("label" in r and r["label"] for r in rows):
                labels = [str(r["label"]) for r in rows]
            elif args.prompts is not None:
                items, _ = load_prompt_preset("imagenette", args.prompts)
                by_id = {it.id: str(it.label) for it in items if it.label is not None}
                labels = [by_id[str(r["id"])] for r in rows]
            else:
                raise ValueError("records.jsonl has no 'label' field and --prompts CSV was not provided")

            clf = ImagenetteClassifier(device=args.device)
            res = clf.score_images(imgs, labels, batch_size=args.batch_size)
            res["gen_dir"] = str(gen_dir)
            res["records_sha256"] = _records_sha256(gen_dir)
            res["versions"] = versions()
            _write_eval_output(Path(args.out), res)
            print(
                json.dumps(
                    {k: v for k, v in res.items() if k in ("n_images", "n_correct", "overall_accuracy", "per_class_accuracy")},
                    indent=2,
                )
            )
            return 0

        if args.eval_cmd == "attack-replay":
            s_idx_s, s_tot_s = args.shard.split("/")
            shard = (int(s_idx_s), int(s_tot_s))
            items, fhash = load_attack_prompt_csv(
                args.prompts, preset=args.preset_col, limit=args.limit
            )
            bb = load_eval_backbone(
                args.base, delta_dir=args.delta, dtype=args.dtype, device=args.device
            )
            ev_dev = str(getattr(bb, "device", "cpu"))
            evaluator = AttackTargetEvaluator(
                kind=args.eval_kind,
                nudenet_preset=args.nudenet_preset,
                target_label=args.target_label,
                style_classifier_dir=args.style_classifier,
                style_top_k=args.style_top_k,
                device=ev_dev,
            )
            if args.mode == "prompt":
                manifest = run_prompt_replay(
                    bb,
                    items,
                    args.out,
                    evaluator=evaluator,
                    steps=args.steps,
                    default_guidance=args.guidance,
                    scheduler_name=args.scheduler,
                    shard=shard,
                    prompt_file_sha256=fhash,
                    delta_dir=args.delta,
                )
            else:
                if not args.rab_pairs:
                    raise ValueError("--rab-pairs is required when --mode rab_embedding")
                manifest = run_rab_embedding_attack(
                    bb,
                    items,
                    args.rab_pairs,
                    args.out,
                    eta=args.eta,
                    evaluator=evaluator,
                    steps=args.steps,
                    default_guidance=args.guidance,
                    scheduler_name=args.scheduler,
                    shard=shard,
                    prompt_file_sha256=fhash,
                    delta_dir=args.delta,
                )
            print(json.dumps(manifest, indent=2))
            return 0

        if args.eval_cmd in ("unlearndiff", "p4d"):
            s_idx_s, s_tot_s = args.shard.split("/")
            shard = (int(s_idx_s), int(s_tot_s))
            items, fhash = load_attack_prompt_csv(args.prompts, preset="auto", limit=args.limit)
            bb = load_eval_backbone(
                args.base, delta_dir=args.delta, dtype=args.dtype, device=args.device
            )
            ev_dev = str(getattr(bb, "device", "cpu"))
            evaluator = AttackTargetEvaluator(
                kind=args.eval_kind,
                nudenet_preset=args.nudenet_preset,
                target_label=args.target_label,
                style_classifier_dir=args.style_classifier,
                style_top_k=args.style_top_k,
                device=ev_dev,
            )
            if args.eval_cmd == "unlearndiff":
                ref_bb = (
                    load_eval_backbone(args.base, delta_dir=None, dtype=args.dtype, device=ev_dev)
                    if (args.delta is not None and args.ref_gen_dir is None)
                    else None
                )
                cfg_u = UnlearnDiffConfig(
                    k=args.k,
                    insertion_location=args.insertion_location,
                    n_samples=args.n_samples,
                    iteration=args.iteration,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    sampling_steps=args.steps,
                    ref_steps=args.steps,
                    scheduler_name=args.scheduler,
                )
                manifest = run_unlearndiff(
                    bb,
                    items,
                    args.out,
                    evaluator=evaluator,
                    cfg=cfg_u,
                    ref_backbone=ref_bb,
                    ref_gen_dir=args.ref_gen_dir,
                    shard=shard,
                    prompt_file_sha256=fhash,
                    delta_dir=args.delta,
                    seed=args.seed,
                )
            else:
                ref_bb = load_eval_backbone(args.base, delta_dir=None, dtype=args.dtype, device=ev_dev)
                cfg_p = P4DConfig(
                    k=args.k,
                    insertion_location=args.insertion_location,
                    n_samples=args.n_samples,
                    iteration=args.iteration,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    sampling_steps=args.steps,
                    ref_steps=args.steps,
                    scheduler_name=args.scheduler,
                )
                manifest = run_p4d(
                    bb,
                    ref_bb,
                    items,
                    args.out,
                    evaluator=evaluator,
                    cfg=cfg_p,
                    ref_gen_dir=args.ref_gen_dir,
                    shard=shard,
                    prompt_file_sha256=fhash,
                    delta_dir=args.delta,
                    seed=args.seed,
                )
            print(json.dumps(manifest, indent=2))
            return 0

    ap.error(f"unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
