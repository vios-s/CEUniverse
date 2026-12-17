# MIT License — Copyright (c) 2026 CEUniverse authors
"""Compute clean-fid legacy_pytorch InceptionV3 stats for MS-COCO val2014.

Reads a local copy of the COCO `val2014.zip` given with `--zip` (extracting
into a pod-local temp directory in `/tmp` to avoid 40k small files on NFS) and
writes `.npz` feature statistics for:
  - val2014_all_fid_stats.npz (all 40,504 val2014 images)
  - coco30k_fid_stats.npz     (exact 30,000 coco_id subset from coco_30k.csv)
  - coco10k_fid_stats.npz     (exact first 10,000 coco_id subset from coco_30k.csv)
into `$CEU_DATA_DIR/coco2014_val/` with README.md, SHA256SUMS, and group permissions.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ceu.eval.metrics.fid import save_stats
from ceu.manifest import sha256_file


def _sha256_large(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def _parse_coco_id(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[-1])


def _load_coco_csv_ids(csv_path: Path) -> list[int]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return [int(row["coco_id"]) for row in csv.DictReader(f)]


def _extract_all_features(
    image_paths: list[Path],
    *,
    device: str,
    batch_size: int,
) -> np.ndarray:
    from cleanfid.features import build_feature_extractor
    from cleanfid.resize import build_resizer

    dev = torch.device(device)
    extractor = build_feature_extractor(mode="legacy_pytorch", device=dev, use_dataparallel=False)
    resizer = build_resizer("legacy_pytorch")

    feats: list[np.ndarray] = []
    n = len(image_paths)
    t0 = time.monotonic()
    for start in range(0, n, batch_size):
        batch_imgs = []
        for p in image_paths[start : start + batch_size]:
            im = np.asarray(Image.open(p).convert("RGB"))
            resized = resizer(im)
            batch_imgs.append(torch.from_numpy(resized).permute(2, 0, 1).to(torch.float32))
        batch = torch.stack(batch_imgs, dim=0).to(dev)
        with torch.no_grad():
            out = extractor(batch)
        feats.append(out.detach().cpu().numpy().astype(np.float64))
        done = min(start + batch_size, n)
        if done % (batch_size * 10) == 0 or done == n:
            elapsed = time.monotonic() - t0
            print(f"[val2014] features {done}/{n} ({elapsed:.1f}s)", flush=True)
    return np.concatenate(feats, axis=0)


def _stats_from_features(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(feats, axis=0)
    sigma = np.cov(feats, rowvar=False)
    return mu, sigma


def main() -> int:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description="Build MS-COCO val2014 FID stats from local val2014.zip")
    ap.add_argument("--zip", required=True, help="COCO val2014.zip")
    ap.add_argument("--csv", default=os.environ.get("CEU_DATA_DIR", "assets/datasets") + "/coco30k_captions/coco_30k.csv")
    ap.add_argument("--out-dir", default=str(Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "coco2014_val"))
    ap.add_argument("--tmp-root", default="/tmp")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    if not zip_path.is_file():
        raise FileNotFoundError(f"missing COCO zip: {zip_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"missing COCO captions CSV: {csv_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="coco_val2014_", dir=args.tmp_root))
    try:
        t0 = time.monotonic()
        print(f"[val2014] extracting {zip_path} -> {work_dir}", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(work_dir)
        print(f"[val2014] extracted in {time.monotonic() - t0:.1f}s", flush=True)

        image_paths = sorted(work_dir.rglob("*.jpg"))
        if not image_paths:
            raise RuntimeError(f"no .jpg files found after extracting {zip_path}")
        id_to_idx = {_parse_coco_id(p): i for i, p in enumerate(image_paths)}

        csv_ids = _load_coco_csv_ids(csv_path)
        missing = [cid for cid in csv_ids if cid not in id_to_idx]
        if missing:
            raise RuntimeError(f"missing {len(missing)} coco_ids in {zip_path}, e.g. {missing[:5]}")

        all_feats = _extract_all_features(image_paths, device=args.device, batch_size=args.batch_size)

        idx_30k = [id_to_idx[cid] for cid in csv_ids[:30000]]
        idx_10k = [id_to_idx[cid] for cid in csv_ids[:10000]]

        mu_all, s_all = _stats_from_features(all_feats)
        mu_30k, s_30k = _stats_from_features(all_feats[idx_30k])
        mu_10k, s_10k = _stats_from_features(all_feats[idx_10k])

        f_all = save_stats(out_dir / "val2014_all_fid_stats.npz", mu_all, s_all)
        f_30k = save_stats(out_dir / "coco30k_fid_stats.npz", mu_30k, s_30k)
        f_10k = save_stats(out_dir / "coco10k_fid_stats.npz", mu_10k, s_10k)

        zip_sha = _sha256_large(zip_path)
        csv_sha = sha256_file(csv_path)
        sums = [f"{sha256_file(p)}  {p.name}\n" for p in (f_all, f_30k, f_10k)]
        (out_dir / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")

        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        readme = f"""# MS-COCO val2014 clean-fid Reference Statistics (`legacy_pytorch`)

- **Local source archive:** `{zip_path}` (reused from shared `datasets/coco/`, no external download)
- **Source archive SHA-256:** `{zip_sha}`
- **Captions subset definition:** `{csv_path}` (`sha256`: `{csv_sha}`)
- **Licence:** CC-BY-4.0 (MS-COCO 2014 captions & images attribution; Flickr image terms apply to original photos)
- **Feature extractor:** `clean-fid` `mode="legacy_pytorch"` (`InceptionV3`, 299x299 bilinear resize)
- **Generated (UTC):** {today}

## Files & Image Counts

| File | Description | Count |
|---|---|---|
| `val2014_all_fid_stats.npz` | All images in `val2014.zip` | {len(image_paths)} |
| `coco30k_fid_stats.npz` | Exact 30,000 `coco_id`s from `coco_30k.csv` | {len(idx_30k)} |
| `coco10k_fid_stats.npz` | Exact first 10,000 `coco_id`s from `coco_30k.csv` | {len(idx_10k)} |
"""
        (out_dir / "README.md").write_text(readme, encoding="utf-8")

        for root, dirs, files in os.walk(out_dir):
            os.chmod(root, 0o2775 if root == str(out_dir) else 0o775)
            for d in dirs:
                os.chmod(os.path.join(root, d), 0o775)
            for fn in files:
                os.chmod(os.path.join(root, fn), 0o664)
        print(f"[val2014] wrote stats to {out_dir} in {time.monotonic() - t0:.1f}s", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
