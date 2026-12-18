# MIT License — Copyright (c) 2026 CEUniverse authors
"""Make README.md links absolute before building for PyPI, where relative links do not resolve."""
import re
from pathlib import Path

REPO = "https://github.com/vios-s/CEUniverse"
p = Path(__file__).resolve().parents[1] / "README.md"
s = p.read_text(encoding="utf-8")
s = re.sub(r'(src|srcset)="(?!https?:)([^"]+)"', rf'\1="{REPO}/raw/main/\2"', s)
s = re.sub(r"\]\((?!https?:|#|mailto:)([^)\s]+)\)", rf"]({REPO}/blob/main/\1)", s)
p.write_text(s, encoding="utf-8")
