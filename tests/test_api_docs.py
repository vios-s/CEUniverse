# MIT License — Copyright (c) 2026 CEUniverse authors
"""The generated API pages must match the code; regenerate with `python scripts/make_api_docs.py`."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_api_pages_are_up_to_date() -> None:
    spec = importlib.util.spec_from_file_location("make_api_docs", ROOT / "scripts" / "make_api_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for path, make in mod.PAGES.items():
        assert (ROOT / path).read_text(encoding="utf-8") == make(), f"{path} is out of date: run scripts/make_api_docs.py"
