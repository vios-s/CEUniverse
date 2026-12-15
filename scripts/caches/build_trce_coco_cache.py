# MIT License — Copyright (c) 2026 CEUniverse authors
# Clean-room COCO-30k prior cache builder for closed-form cross-attention preservation.
"""Build float64-accumulated COCO-30k cross-attention prior covariance cache on SD1.4."""
from __future__ import annotations

import os
import argparse
import csv
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from ceu.backbones.base import load_backbone
from ceu.manifest import component_hashes, sha256_file, versions
from ceu.spec import BackboneRef

DEFAULT_BASE = Path(
    os.environ.get("CEU_SD14_PATH", "assets/models/sd14")
)
DEFAULT_COCO_CSV = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "coco30k_captions/coco_30k.csv"
DEFAULT_OUT_DIR = Path(os.environ.get("CEU_DATA_DIR", "assets/datasets")) / "caches/trce_mit_coco30k"
UPSTREAM_TRACE_PER_UNIT = 37850022834.0 / 30000.0  # 1261667.4278 from cache_coco.pt


@torch.no_grad()
def build_cache(
    *,
    base_path: Path,
    coco_csv: Path,
    out_dir: Path,
    device: str = "cuda",
    batch_size: int = 256,
    limit: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    csv_sha = sha256_file(coco_csv)
    prompts: list[str] = []
    with open(coco_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            prompts.append(str(row["prompt"]))
            if limit is not None and len(prompts) >= limit:
                break
    if not prompts:
        raise ValueError(f"no prompts found in {coco_csv}")

    bb = load_backbone(BackboneRef(id="sd14", path=base_path, dtype="float32"), device=device)
    comp_hashes = component_hashes(base_path)
    dev = bb.device

    p2_accum: torch.Tensor | None = None
    seq_len = 0
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        cond = bb.encode(batch, grad=False)
        toks = cond.tokens.detach()  # [B, T, D]
        if p2_accum is None:
            seq_len = int(toks.shape[1])
            d_in = int(toks.shape[2])
            p2_accum = torch.zeros((d_in, d_in), dtype=torch.float64, device=dev)
        flat = toks.reshape(-1, toks.shape[-1]).to(dtype=torch.float64)
        p2_accum.add_(flat.T @ flat)

    assert p2_accum is not None
    p2_cpu = p2_accum.cpu()
    p2_f32 = p2_cpu.to(torch.float32)

    ca_layers = bb.cross_attn_layers()
    mats = [layer.to_v for layer in ca_layers] + [layer.to_k for layer in ca_layers]
    cache_dict: dict[str, torch.Tensor] = {}
    for idx, proj in enumerate(mats):
        w0 = proj.weight.detach().to(device=dev, dtype=torch.float64)
        p1_f32 = (w0 @ p2_accum).cpu().to(torch.float32)
        cache_dict[f"{idx}_for_mat1"] = p1_f32
        cache_dict[f"{idx}_for_mat2"] = p2_f32

    trace_f64 = float(p2_cpu.trace().item())
    eff_prior_denom = round(trace_f64 / UPSTREAM_TRACE_PER_UNIT, 4)

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        out_dir.chmod(0o2775)
    except OSError:
        pass

    pt_name = "cache_coco30k_esd_base.pt"
    tmp_pt = Path("/tmp") / f"{pt_name}.{int(time.time())}.tmp"
    torch.save(cache_dict, tmp_pt)
    tmp_pt.chmod(0o664)
    pt_dest = out_dir / pt_name
    shutil.move(str(tmp_pt), str(pt_dest))
    pt_dest.chmod(0o664)
    pt_sha = sha256_file(pt_dest)

    wall_s = round(time.perf_counter() - t0, 3)
    meta = {
        "schema_version": "1.0",
        "kind": "trce_mit_coco30k_prior_cache",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_path": str(base_path),
        "base_component_sha256s": comp_hashes,
        "coco_csv": str(coco_csv),
        "coco_csv_sha256": csv_sha,
        "n_captions": len(prompts),
        "n_tokens_per_caption": seq_len,
        "n_projected_layers": len(mats),
        "trace_mat2_f64": trace_f64,
        "upstream_trace_per_unit": UPSTREAM_TRACE_PER_UNIT,
        "effective_prior_denom": eff_prior_denom,
        "pt_file": pt_name,
        "pt_bytes": pt_dest.stat().st_size,
        "pt_sha256": pt_sha,
        "versions": versions(),
        "wall_seconds": wall_s,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    meta_path.chmod(0o664)

    sums_path = out_dir / "SHA256SUMS"
    sums_lines = [
        f"{pt_sha}  {pt_name}\n",
        f"{sha256_file(meta_path)}  meta.json\n",
    ]
    sums_path.write_text("".join(sums_lines), encoding="utf-8")
    sums_path.chmod(0o664)

    readme_path = out_dir / "README.md"
    readme_path.write_text(
        "\n".join(
            [
                "# Clean-Room MIT COCO-30k Cross-Attention Prior Cache",
                "",
                "- **Generator script:** `CEUniverse/scripts/caches/build_trce_coco_cache.py` (MIT Licence)",
                f"- **Base model:** `{base_path}` (`unet`: `{comp_hashes.get('unet', '')}`)",
                f"- **Captions source:** `{coco_csv}` (`{len(prompts)}` captions x `{seq_len}` tokens, SHA-256 `{csv_sha}`)",
                f"- **Updated (UTC):** {meta['created_utc']}",
                f"- **`P2` trace (`float64`):** `{trace_f64:.4f}`",
                f"- **`effective_prior_denom`:** `{eff_prior_denom}` (matches upstream `cache_coco.pt` trace/30000 = `{UPSTREAM_TRACE_PER_UNIT:.4f}`)",
                "",
                "## Files",
                "",
                "| Filename | Bytes | SHA-256 |",
                "|---|---|---|",
                f"| `{pt_name}` | {meta['pt_bytes']} | `{pt_sha}` |",
                f"| `meta.json` | {meta_path.stat().st_size} | `{sha256_file(meta_path)}` |",
                "",
            ]
        ),
        encoding="utf-8",
    )
    readme_path.chmod(0o664)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Build MIT COCO-30k TRCE prior cache.")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--coco-csv", type=Path, default=DEFAULT_COCO_CSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    meta = build_cache(
        base_path=args.base,
        coco_csv=args.coco_csv,
        out_dir=args.out_dir,
        device=args.device,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
