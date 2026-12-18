# MIT License — Copyright (c) 2026 CEUniverse authors
"""Kept for the job files: same as `ceu bench`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ceu.bench.tier_a import main  # noqa: E402

main()
