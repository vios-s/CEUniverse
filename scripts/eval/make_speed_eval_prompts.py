# MIT License — Copyright (c) 2026 CEUniverse authors
# Incorporates prompt templates from Ouxiang-Li/SPEED::src/template.py (Apache-2.0).
"""Build deterministic SPEED instance (4,000) and style (1,500) evaluation CSVs."""
from __future__ import annotations

import os
import csv
import hashlib
import importlib.util
import shutil
from datetime import datetime, timezone
from pathlib import Path

TEMPLATE_PY = Path(
    os.environ.get("CEU_SPEED_TEMPLATE_PY", "third_party/SPEED/src/template.py")
)
OUT_DIR = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "speed_prompts"

INSTANCE_CONCEPTS: tuple[str, ...] = (
    "Snoopy",
    "Mickey",
    "Spongebob",
    "Pikachu",
    "Hello Kitty",
)
STYLE_ARTISTS: tuple[str, ...] = (
    "Van Gogh",
    "Picasso",
    "Monet",
    "Paul Gauguin",
    "Caravaggio",
)


def _load_templates() -> tuple[list[str], list[str]]:
    spec = importlib.util.spec_from_file_location("speed_template", str(TEMPLATE_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.imagenet_templates), list(mod.painting_templates)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_eval_csv(
    path: Path,
    concepts: tuple[str, ...],
    templates: list[str],
    *,
    num_samples: int = 10,
) -> int:
    rows: list[tuple[int, str, int, str]] = []
    idx = 0
    for concept in concepts:
        for tpl in templates:
            prompt = tpl.format(concept)
            for sample_idx in range(num_samples):
                rows.append((idx, prompt, sample_idx, concept))
                idx += 1

    tmp = Path("/tmp") / f"{path.name}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_number", "prompt", "evaluation_seed", "class"])
        writer.writerows(rows)
    tmp.chmod(0o664)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(path))
    path.chmod(0o664)
    return len(rows)


def main() -> int:
    imagenet_templates, painting_templates = _load_templates()
    assert len(imagenet_templates) == 80, f"expected 80 imagenet_templates, got {len(imagenet_templates)}"
    assert len(painting_templates) == 30, f"expected 30 painting_templates, got {len(painting_templates)}"

    n_inst = _write_eval_csv(
        OUT_DIR / "instance_eval_4000.csv", INSTANCE_CONCEPTS, imagenet_templates, num_samples=10
    )
    n_style = _write_eval_csv(
        OUT_DIR / "style_eval_1500.csv", STYLE_ARTISTS, painting_templates, num_samples=10
    )
    assert n_inst == 4000
    assert n_style == 1500

    csv_files = sorted(p for p in OUT_DIR.glob("*.csv"))
    sums_lines: list[str] = []
    table_rows: list[str] = []
    for p in csv_files:
        digest = _sha256_file(p)
        sums_lines.append(f"{digest}  {p.name}\n")
        table_rows.append(f"| `{p.name}` | {p.stat().st_size} | `{digest}` |")

    sums_path = OUT_DIR / "SHA256SUMS"
    sums_path.write_text("".join(sums_lines), encoding="utf-8")
    sums_path.chmod(0o664)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    readme = "\n".join(
        [
            "# SPEED Benchmark Prompt CSVs",
            "",
            "- **Source:** https://github.com/Ouxiang-Li/SPEED (copied / derived from `Ouxiang-Li/SPEED data/` and `src/template.py`)",
            f"- **Updated (UTC):** {now}",
            "- **Licence:** Apache License 2.0",
            "",
            "## Evaluation CSVs",
            "- `instance_eval_4000.csv`: 5 instance concepts (`Snoopy`, `Mickey`, `Spongebob`, `Pikachu`, `Hello Kitty`) x 80 `imagenet_templates` x 10 seeds (`0..9`) = 4,000 rows.",
            "- `style_eval_1500.csv`: 5 artists (`Van Gogh`, `Picasso`, `Monet`, `Paul Gauguin`, `Caravaggio`) x 30 `painting_templates` x 10 seeds (`0..9`) = 1,500 rows.",
            "",
            "## Files",
            "",
            "| Filename | Bytes | SHA-256 |",
            "|---|---|---|",
            *table_rows,
            "",
        ]
    )
    readme_path = OUT_DIR / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    readme_path.chmod(0o664)
    print(f"wrote instance_eval_4000.csv ({n_inst}) and style_eval_1500.csv ({n_style})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
