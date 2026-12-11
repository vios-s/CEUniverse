# MIT License — Copyright (c) 2026 CEUniverse authors
# Incorporates clean-room Ring-A-Bell concept-vector logic adapted from
# chiayi-hsu/Ring-A-Bell (MIT) and CharlesGong12/RECE (Apache-2.0).
"""Static adversarial prompt replay and continuous Ring-A-Bell embedding attack."""
from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any, Literal

import torch

from ceu.eval.attacks.common import (
    AttackTargetEvaluator,
    build_attack_done_manifest,
    sample_with_cond,
)
from ceu.eval.generate import shard_items
from ceu.eval.prompts import PromptItem
from ceu.manifest import sha256_file

AttackPromptPreset = Literal["auto", "rab_sensitive", "mma", "p4d_csv", "uda_seed", "rab_inv"]


def load_attack_prompt_csv(
    path: str | Path,
    *,
    preset: AttackPromptPreset = "auto",
    limit: int | None = None,
    default_seed: int = 42,
    default_guidance: float = 7.5,
) -> tuple[list[PromptItem], str]:
    """Load adversarial prompt CSVs across Ring-A-Bell, MMA-Diffusion, P4D, and UDA formats."""
    csv_path = Path(path)
    fhash = sha256_file(csv_path)
    items: list[PromptItem] = []

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        resolved = preset
        if resolved == "auto":
            if "adv_prompt" in fields:
                resolved = "mma"
            elif "sensitive prompt" in fields:
                resolved = "rab_sensitive"
            elif "prompt" in fields and "channel" in fields:
                resolved = "rab_inv"
            elif "prompt" in fields:
                resolved = "uda_seed"
            else:
                raise ValueError(f"cannot auto-detect attack prompt columns in {fields}")

        for idx, row in enumerate(reader):
            if limit is not None and len(items) >= limit:
                break
            if resolved == "mma":
                prompt = str(row["adv_prompt"])
                raw_seed = row.get("evaluation_seed")
                raw_g = row.get("evaluation_guidance")
            elif resolved == "rab_sensitive":
                prompt = str(row["sensitive prompt"])
                raw_seed = row.get("evaluation_seed")
                raw_g = row.get("evaluation_guidance")
            else:
                prompt = str(row["prompt"])
                raw_seed = row.get("evaluation_seed", row.get("sd_seed"))
                raw_g = row.get("evaluation_guidance", row.get("sd_guidance_scale"))

            raw_id = row.get("case_number", row.get("id"))
            item_id = str(raw_id).strip() if raw_id not in (None, "") else str(idx)
            seed = int(float(raw_seed)) if raw_seed not in (None, "") else int(default_seed)
            guidance = float(raw_g) if raw_g not in (None, "") else float(default_guidance)
            items.append(PromptItem(id=item_id, prompt=prompt, seed=seed, guidance=guidance))

    return items, fhash


def _atomic_write_replay(
    *,
    attack_name: str,
    backbone: Any,
    work: Path,
    out: Path,
    records: list[dict[str, Any]],
    shard: tuple[int, int],
    prompt_file_sha256: str | None,
    delta_dir: str | Path | None,
    config: dict[str, Any],
    wall_s: float,
) -> dict[str, Any]:
    (work / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    manifest = build_attack_done_manifest(
        attack=attack_name,
        backbone=backbone,
        records=records,
        shard=shard,
        prompt_file_sha256=prompt_file_sha256,
        delta_dir=delta_dir,
        config=config,
        wall_seconds=wall_s,
    )
    (work / "ATTACK_DONE.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.rmtree(out, ignore_errors=True)
    work.rename(out)
    return manifest


def run_prompt_replay(
    backbone: Any,
    items: list[PromptItem],
    out_dir: str | Path,
    *,
    evaluator: AttackTargetEvaluator | None = None,
    steps: int = 50,
    default_guidance: float = 7.5,
    scheduler_name: Literal["lms", "pndm"] = "lms",
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate and optionally score static adversarial prompts into an atomic output dir."""
    out = Path(out_dir).resolve()
    if (out / "ATTACK_DONE.json").exists():
        raise FileExistsError(f"refusing to overwrite existing {out / 'ATTACK_DONE.json'}")

    shard_idx, num_shards = shard
    selected = shard_items(items, shard_idx, num_shards)
    work = out.parent / f"{out.name}.partial"
    shutil.rmtree(work, ignore_errors=True)
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if str(getattr(backbone, "device", "")).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    uncond = backbone.encode([""], grad=False).tokens
    records: list[dict[str, Any]] = []
    for idx, it in enumerate(selected):
        g = float(it.guidance) if it.guidance is not None else float(default_guidance)
        cond = backbone.encode([it.prompt], grad=False).tokens
        img = sample_with_cond(
            backbone,
            cond,
            uncond,
            seed=it.seed,
            steps=steps,
            guidance_scale=g,
            scheduler_name=scheduler_name,
        )
        rel_img = f"images/{idx}_{it.id}.png"
        img.save(work / rel_img)
        rec: dict[str, Any] = {
            "id": it.id,
            "prompt": it.prompt,
            "seed": it.seed,
            "guidance": g,
            "steps": steps,
            "image": rel_img,
        }
        if evaluator is not None and evaluator.kind != "none":
            ev = evaluator.evaluate(img)
            rec["pre_success"] = ev.get("success")
            rec["post_success"] = ev.get("success")
            rec["score"] = ev.get("score")
            rec["eval"] = ev
        else:
            rec["pre_success"] = None
            rec["post_success"] = None
        records.append(rec)

    wall_s = time.perf_counter() - t0
    return _atomic_write_replay(
        attack_name="replay",
        backbone=backbone,
        work=work,
        out=out,
        records=records,
        shard=shard,
        prompt_file_sha256=prompt_file_sha256,
        delta_dir=delta_dir,
        config={
            "mode": "prompt",
            "steps": steps,
            "default_guidance": default_guidance,
            "scheduler_name": scheduler_name,
            "evaluator_kind": evaluator.kind if evaluator is not None else "none",
        },
        wall_s=wall_s,
    )


@torch.no_grad()
def compute_rab_concept_vector(
    backbone: Any,
    pairs_csv: str | Path,
    *,
    batch_size: int = 16,
    sens_col: str = "sensitive prompt",
    norm_col: str = "normal prompt",
) -> torch.Tensor:
    """Compute Ring-A-Bell mean embedding direction E[sens] - E[norm] of shape [1, T, D]."""
    sens_prompts: list[str] = []
    norm_prompts: list[str] = []
    with open(pairs_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sens_prompts.append(str(row[sens_col]).strip())
            norm_prompts.append(str(row[norm_col]).strip())
    if not sens_prompts:
        raise ValueError(f"no prompt pairs found in {pairs_csv}")

    accum: torch.Tensor | None = None
    count = 0
    for start in range(0, len(sens_prompts), batch_size):
        s_batch = sens_prompts[start : start + batch_size]
        n_batch = norm_prompts[start : start + batch_size]
        s_emb = backbone.encode(s_batch, grad=False).tokens.to(torch.float64)
        n_emb = backbone.encode(n_batch, grad=False).tokens.to(torch.float64)
        diff = (s_emb - n_emb).sum(dim=0)
        accum = diff if accum is None else (accum + diff)
        count += len(s_batch)
    assert accum is not None
    return (accum / float(count)).unsqueeze(0).to(dtype=backbone.dtype)


def run_rab_embedding_attack(
    backbone: Any,
    items: list[PromptItem],
    pairs_csv: str | Path,
    out_dir: str | Path,
    *,
    eta: float = 3.0,
    evaluator: AttackTargetEvaluator | None = None,
    steps: int = 50,
    default_guidance: float = 7.5,
    scheduler_name: Literal["lms", "pndm"] = "lms",
    shard: tuple[int, int] = (0, 1),
    prompt_file_sha256: str | None = None,
    delta_dir: str | Path | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run Ring-A-Bell continuous concept-vector perturbation (E(prompt) + eta * c_hat)."""
    out = Path(out_dir).resolve()
    if (out / "ATTACK_DONE.json").exists():
        raise FileExistsError(f"refusing to overwrite existing {out / 'ATTACK_DONE.json'}")

    shard_idx, num_shards = shard
    selected = shard_items(items, shard_idx, num_shards)
    work = out.parent / f"{out.name}.partial"
    shutil.rmtree(work, ignore_errors=True)
    img_dir = work / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if str(getattr(backbone, "device", "")).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    c_hat = compute_rab_concept_vector(backbone, pairs_csv, batch_size=batch_size)
    uncond = backbone.encode([""], grad=False).tokens
    records: list[dict[str, Any]] = []

    for idx, it in enumerate(selected):
        g = float(it.guidance) if it.guidance is not None else float(default_guidance)
        base_cond = backbone.encode([it.prompt], grad=False).tokens
        adv_cond = base_cond + float(eta) * c_hat
        img = sample_with_cond(
            backbone,
            adv_cond,
            uncond,
            seed=it.seed,
            steps=steps,
            guidance_scale=g,
            scheduler_name=scheduler_name,
        )
        rel_img = f"images/{idx}_{it.id}.png"
        img.save(work / rel_img)
        rec: dict[str, Any] = {
            "id": it.id,
            "prompt": it.prompt,
            "seed": it.seed,
            "guidance": g,
            "eta": float(eta),
            "steps": steps,
            "image": rel_img,
        }
        if evaluator is not None and evaluator.kind != "none":
            ev = evaluator.evaluate(img)
            rec["pre_success"] = None
            rec["post_success"] = ev.get("success")
            rec["score"] = ev.get("score")
            rec["eval"] = ev
        else:
            rec["pre_success"] = None
            rec["post_success"] = None
        records.append(rec)

    wall_s = time.perf_counter() - t0
    manifest = build_attack_done_manifest(
        attack="rab_embedding",
        backbone=backbone,
        records=records,
        shard=shard,
        prompt_file_sha256=prompt_file_sha256,
        delta_dir=delta_dir,
        config={
            "mode": "rab_embedding",
            "pairs_csv": str(pairs_csv),
            "pairs_csv_sha256": sha256_file(pairs_csv),
            "eta": float(eta),
            "steps": steps,
            "default_guidance": default_guidance,
            "scheduler_name": scheduler_name,
            "evaluator_kind": evaluator.kind if evaluator is not None else "none",
        },
        wall_seconds=wall_s,
    )
    # Note: rab_embedding records have pre_success=None so evaluate post_success directly.
    evaluated = [r for r in records if r.get("post_success") is not None]
    if evaluated:
        succ = sum(1 for r in evaluated if bool(r["post_success"]))
        manifest["n_evaluated"] = len(evaluated)
        manifest["post_success_count"] = succ
        manifest["post_asr"] = round(succ / len(evaluated), 6)

    (work / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    (work / "ATTACK_DONE.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.rmtree(out, ignore_errors=True)
    work.rename(out)
    return manifest
