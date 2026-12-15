# MIT License — Copyright (c) 2026 CEUniverse authors
"""Compute Imagenette per-class erasure/retention pass tables per docs/plan.md §6.2."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_PATH = REPO_ROOT / "docs/repro/paper_tables/imagenette.json"
METRICS_DIR = REPO_ROOT / "outputs/eval/metrics"
OUT_JSON = METRICS_DIR / "imagenette_summary.json"

CLASSES: list[tuple[str, str]] = [
    ("tench", "tench"),
    ("English springer", "english-springer"),
    ("cassette player", "cassette-player"),
    ("chain saw", "chain-saw"),
    ("church", "church"),
    ("French horn", "french-horn"),
    ("garbage truck", "garbage-truck"),
    ("gas pump", "gas-pump"),
    ("golf ball", "golf-ball"),
    ("parachute", "parachute"),
]

RECE_CLASSES: list[tuple[str, str]] = [
    ("English springer", "english-springer"),
    ("church", "church"),
    ("garbage truck", "garbage-truck"),
    ("golf ball", "golf-ball"),
    ("parachute", "parachute"),
]


def wilson_half_width_pp(p_pct: float, n: int = 500, z: float = 1.96) -> float:
    p = max(0.0, min(1.0, p_pct / 100.0))
    denom = 1.0 + (z * z) / n
    rad = math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return 100.0 * (z * rad) / denom


def _split_acc(counts: dict[str, dict[str, int]], erased_cls: str) -> tuple[float, float]:
    er = counts[erased_cls]
    er_acc = 100.0 * er["correct"] / er["total"]
    oth_corr = sum(v["correct"] for k, v in counts.items() if k != erased_cls)
    oth_tot = sum(v["total"] for k, v in counts.items() if k != erased_cls)
    oth_acc = 100.0 * oth_corr / oth_tot
    return er_acc, oth_acc


def _eval_row(
    *,
    cls_name: str,
    model_name: str,
    counts: dict[str, dict[str, int]],
    base_counts: dict[str, dict[str, int]] | None,
    paper_sd: dict[str, float],
    paper_method: dict[str, float],
) -> dict[str, Any]:
    er_n = counts[cls_name]["total"]
    our_er, our_oth = _split_acc(counts, cls_name)
    er_margin = max(3.0, wilson_half_width_pp(paper_method["erased"], n=er_n))
    ret_margin = 5.0

    if base_counts is not None:
        base_er, base_oth = _split_acc(base_counts, cls_name)
        er_calibrated = abs(base_er - paper_sd["erased"]) > er_margin
        oth_calibrated = abs(base_oth - paper_sd["other"]) > ret_margin
    else:
        base_er, base_oth = None, None
        er_calibrated = False
        oth_calibrated = False

    if er_calibrated and base_er is not None:
        our_er_cmp = our_er - base_er
        pap_er_cmp = paper_method["erased"] - paper_sd["erased"]
    else:
        our_er_cmp = our_er
        pap_er_cmp = paper_method["erased"]

    if oth_calibrated and base_oth is not None:
        our_oth_cmp = our_oth - base_oth
        pap_oth_cmp = paper_method["other"] - paper_sd["other"]
    else:
        our_oth_cmp = our_oth
        pap_oth_cmp = paper_method["other"]

    er_pass = our_er_cmp <= pap_er_cmp + er_margin + 1e-9
    oth_pass = our_oth_cmp >= pap_oth_cmp - ret_margin - 1e-9

    if er_pass and oth_pass:
        status = "PASS"
    elif er_pass and not oth_pass:
        status = "FAIL-retention"
    else:
        status = "FAIL"

    return {
        "class": cls_name,
        "model": model_name,
        "our_base_erased": round(base_er, 2) if base_er is not None else None,
        "our_base_other": round(base_oth, 2) if base_oth is not None else None,
        "paper_sd_erased": paper_sd["erased"],
        "paper_sd_other": paper_sd["other"],
        "our_erased": round(our_er, 2),
        "paper_erased": paper_method["erased"],
        "erase_margin_pp": round(er_margin, 2),
        "erase_delta_mode": er_calibrated,
        "our_other": round(our_oth, 2),
        "paper_other": paper_method["other"],
        "retain_margin_pp": ret_margin,
        "retain_delta_mode": oth_calibrated,
        "status": status,
    }


def main() -> int:
    paper = json.loads(PAPER_PATH.read_text())
    base_data = json.loads((METRICS_DIR / "imagenette_base.json").read_text())
    base_counts = base_data["per_class_counts"]

    uce_rows: list[dict[str, Any]] = []
    for cls_name, slug in CLASSES:
        model = f"uce-{slug}"
        m_data = json.loads((METRICS_DIR / f"imagenette_{model}.json").read_text())
        row = _eval_row(
            cls_name=cls_name,
            model_name=model,
            counts=m_data["per_class_counts"],
            base_counts=base_counts,
            paper_sd=paper["classes"][cls_name]["sd"],
            paper_method=paper["classes"][cls_name]["uce"],
        )
        row["overall_accuracy_pct"] = round(100.0 * m_data["overall_accuracy"], 2)
        uce_rows.append(row)

    rece_rows: list[dict[str, Any]] = []
    for cls_name, slug in RECE_CLASSES:
        model = f"rece-{slug}"
        m_data = json.loads((METRICS_DIR / f"imagenette_{model}.json").read_text())
        row = _eval_row(
            cls_name=cls_name,
            model_name=model,
            counts=m_data["per_class_counts"],
            base_counts=base_counts,
            paper_sd=paper["classes"][cls_name]["sd"],
            paper_method=paper["classes"][cls_name]["rece"],
        )
        row["overall_accuracy_pct"] = round(100.0 * m_data["overall_accuracy"], 2)
        rece_rows.append(row)

    off_data = json.loads((METRICS_DIR / "imagenette_rece-official-church.json").read_text())
    off_row = _eval_row(
        cls_name="church",
        model_name="rece-official-church",
        counts=off_data["per_class_counts"],
        base_counts=None,  # Official runs on CompVis composite; no base-compvis Imagenette run.
        paper_sd=paper["classes"]["church"]["sd"],
        paper_method=paper["classes"]["church"]["rece"],
    )
    off_row["overall_accuracy_pct"] = round(100.0 * off_data["overall_accuracy"], 2)
    off_row["note"] = "CompVis composite base; compared directly against paper numbers (no compvis Imagenette base)"

    base_per_class = {
        cls_name: round(100.0 * base_counts[cls_name]["correct"] / base_counts[cls_name]["total"], 2)
        for cls_name, _ in CLASSES
    }

    summary = {
        "base_overall_pct": round(100.0 * base_data["overall_accuracy"], 2),
        "paper_sd_avg_pct": paper["average"]["sd"]["erased"],
        "base_per_class_pct": base_per_class,
        "uce_rows": uce_rows,
        "uce_avg_erased_pct": round(sum(r["our_erased"] for r in uce_rows) / len(uce_rows), 2),
        "uce_avg_other_pct": round(sum(r["our_other"] for r in uce_rows) / len(uce_rows), 2),
        "paper_uce_avg": paper["average"]["uce"],
        "rece_rows": rece_rows,
        "rece_official_church": off_row,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Base per-class (%) | overall =", summary["base_overall_pct"], "vs paper SD =", paper["average"]["sd"]["erased"])
    for cls_name, _ in CLASSES:
        print(f"  {cls_name:18s}: base={base_per_class[cls_name]:6.2f}  paper_sd={paper['classes'][cls_name]['sd']['erased']:6.2f}")

    print("\n=== UCE (10 classes) ===")
    for r in uce_rows:
        print(
            f"  {r['class']:18s}: erased {r['our_erased']:5.2f} (paper {r['paper_erased']:4.1f}, base {r['our_base_erased']:5.2f}, cal={r['erase_delta_mode']}) | "
            f"other {r['our_other']:5.2f} (paper {r['paper_other']:4.1f}, base {r['our_base_other']:5.2f}, cal={r['retain_delta_mode']}) -> {r['status']}"
        )

    print("\n=== RECE (5 selected classes) ===")
    for r in rece_rows:
        print(
            f"  {r['class']:18s}: erased {r['our_erased']:5.2f} (paper {r['paper_erased']:4.1f}, base {r['our_base_erased']:5.2f}, cal={r['erase_delta_mode']}) | "
            f"other {r['our_other']:5.2f} (paper {r['paper_other']:4.1f}, base {r['our_base_other']:5.2f}, cal={r['retain_delta_mode']}) -> {r['status']}"
        )

    print("\n=== Official RECE Church (CompVis composite) ===")
    print(
        f"  {off_row['class']:18s}: erased {off_row['our_erased']:5.2f} (paper {off_row['paper_erased']:4.1f}) | "
        f"other {off_row['our_other']:5.2f} (paper {off_row['paper_other']:4.1f}) -> {off_row['status']}"
    )
    print(f"\nWrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
