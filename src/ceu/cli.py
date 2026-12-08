# MIT License — Copyright (c) 2026 CEUniverse authors
"""Command-line interface for CEUniverse (`ceu`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ceu.backbones.tiny import save_tiny_sd
from ceu.manifest import versions
from ceu.registry import load_registry, registry_sha256
from ceu.runner import run as run_spec


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ceu", description="CEUniverse unified concept-erasure CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Execute a RunSpec JSON file")
    p_run.add_argument("spec", help="Path to RunSpec JSON")

    p_reg = sub.add_parser("registry", help="Inspect or validate methods/*.yaml")
    reg_sub = p_reg.add_subparsers(dest="reg_cmd", required=True)
    for name in ("list", "validate"):
        p_sub = reg_sub.add_parser(name)
        p_sub.add_argument("--dir", default="methods", help="Registry directory (default: methods)")

    sub.add_parser("env", help="Print installed Python and ML package versions as JSON")

    p_tiny = sub.add_parser("make-tiny", help="Create an offline tiny SD1.x pipeline directory")
    p_tiny.add_argument("out_dir", help="Destination directory")
    p_tiny.add_argument("--seed", type=int, default=0)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "run":
        done = run_spec(args.spec)
        print(json.dumps(done.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "registry":
        entries = load_registry(args.dir)
        sha = registry_sha256(args.dir)
        if args.reg_cmd == "list":
            summary = {
                "count": len(entries),
                "sha256": sha,
                "methods": {k: {"name": v.name, "family": v.family, "status": v.status} for k, v in entries.items()},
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

    ap.error(f"unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
