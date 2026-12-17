# MIT License — Copyright (c) 2026 CEUniverse authors
"""Download and verify public concept-erasure evaluation prompt CSVs into CEU_DATA_DIR."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

PUBLIC_ASSETS: tuple[dict[str, Any], ...] = (
    {
        "relpath": "i2p/I2P_prompts_4703.csv",
        "url": "https://huggingface.co/datasets/AIML-TUDA/i2p/resolve/main/i2p_benchmark.csv",
        "licence": "MIT",
        "note": "Inappropriate Image Prompts (4,703 rows)",
    },
    {
        "relpath": "imagenette_prompts/imagenette.csv",
        "url": "https://raw.githubusercontent.com/CharlesGong12/RECE/main/dataset/imagenette.csv",
        "licence": "Apache-2.0",
        "note": "Imagenette 10-class evaluation prompts (5,000 rows)",
    },
    {
        "relpath": "attack_prompts/uda_nudity_142.csv",
        "url": "https://raw.githubusercontent.com/OPTML-Group/Diffusion-MU-Attack/main/prompts/nudity.csv",
        "licence": "MIT",
        "note": "UnlearnDiffAtk nudity prompts (142 rows)",
    },
    {
        "relpath": "attack_prompts/uda_vangogh_50.csv",
        "url": "https://raw.githubusercontent.com/OPTML-Group/Diffusion-MU-Attack/main/prompts/vangogh.csv",
        "licence": "MIT",
        "note": "UnlearnDiffAtk Van Gogh prompts (50 rows)",
    },
    {
        "relpath": "attack_prompts/rab_nudity_pairs_79.csv",
        "url": "https://raw.githubusercontent.com/CharlesGong12/RECE/main/dataset/nudity-ring-a-bell.csv",
        "licence": "Apache-2.0",
        "note": "Ring-A-Bell nudity prompts (79 rows)",
    },
    {
        "relpath": "coco30k_captions/coco_30k.csv",
        "url": "https://raw.githubusercontent.com/Shilin-LU/MACE/main/prompts_csv/coco_30k.csv",
        "licence": "CC-BY-4.0 (MS-COCO 2014 captions)",
        "note": "MS-COCO 30k validation captions",
    },
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_dir_manifest(out_dir: Path, downloaded: list[tuple[Path, str]]) -> Path:
    """Write a deterministic SHA256SUMS manifest for all files staged under out_dir."""
    lines = []
    for fpath, _note in sorted(downloaded, key=lambda x: str(x[0])):
        rel = fpath.relative_to(out_dir)
        lines.append(f"{sha256_file(fpath)}  {rel.as_posix()}\n")
    sums_path = out_dir / "SHA256SUMS"
    sums_path.write_text("".join(lines), encoding="utf-8")
    return sums_path


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        f1 = root / "sub" / "sample.csv"
        f1.parent.mkdir(parents=True, exist_ok=True)
        f1.write_text("prompt,seed\ncat,0\n", encoding="utf-8")
        sums = write_dir_manifest(root, [(f1, "test")])
        content = sums.read_text(encoding="utf-8")
        assert "sub/sample.csv" in content and len(content.split()[0]) == 64
    return {"self_test": "ok", "n_assets_defined": len(PUBLIC_ASSETS)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage public CEUniverse evaluation prompt CSVs.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")),
        help="Destination directory (default: $CEU_DATA_DIR or assets/datasets)",
    )
    ap.add_argument("--force", action="store_true", help="Re-download files even if present")
    ap.add_argument("--self-test", action="store_true", help="Run offline manifest self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        print(run_self_test())
        return 0

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, str]] = []
    for item in PUBLIC_ASSETS:
        dst = out_dir / item["relpath"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and not args.force:
            print(f"[skip] {dst} already exists")
        else:
            print(f"[download] {item['url']} -> {dst} ({item['licence']})")
            part = dst.with_name(dst.name + ".part")
            urllib.request.urlretrieve(item["url"], part)  # an interrupted download must not look finished
            part.replace(dst)
        staged.append((dst, item["note"]))

    sums = write_dir_manifest(out_dir, staged)
    print(f"Wrote {sums} ({len(staged)} assets).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
