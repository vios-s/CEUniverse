# MIT License — Copyright (c) 2026 CEUniverse authors
"""Write docs/api.md and docs/method-settings.md from the code: signatures, docstrings, RunSpec fields, CLI help and
every method's HParams. Run it after changing any of them; tests/test_api_docs.py checks the pages are up to date.

    python scripts/make_api_docs.py
"""
from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["COLUMNS"] = "110"  # fixed argparse line width, so the pages do not depend on the terminal

PYTHON_API = {
    "Running a method": ("ceu.runner", ["run", "resolve_hparams"], "ceu.spec", ["load_run_spec"]),
    "Methods": ("ceu.registry", ["default_registry_dir", "load_registry", "get_method_module", "get_method_entry", "plugin_methods", "supported_families"]),
    "Models": ("ceu.backbones.base", ["load_backbone", "backbone_family", "Backbone", "TextCond"]),
    "Generating images": ("ceu.eval.generate", ["load_eval_backbone", "generate"], "ceu.eval.prompts", ["PromptItem", "load_prompt_csv"]),
    "Metrics": (
        "ceu.eval.metrics.nudenet", ["NudityScorer"], "ceu.eval.metrics.clip_score", ["ClipScorer"],
        "ceu.eval.metrics.fid", ["compute_fid", "compute_stats", "save_stats", "load_stats"],
        "ceu.eval.metrics.imagenet_cls", ["ImagenetteClassifier"], "ceu.eval.metrics.style_cls", ["ArtistStyleClassifier"],
    ),
    "Attacks": ("ceu.eval.attacks", ["run_prompt_replay", "run_rab_embedding_attack", "run_unlearndiff", "UnlearnDiffConfig", "run_p4d", "P4DConfig"]),
}


def doc(obj) -> str:
    text = inspect.getdoc(obj) or ""
    if inspect.isclass(obj) and text.startswith(obj.__name__ + "("):  # dataclass default docstring
        return ""
    return re.sub(r"``([^`]+)``", r"`\1`", text).strip()


def signature(name: str, obj) -> str:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return f"```python\n{name}(...)\n```"
    params = []
    for p in sig.parameters.values():
        if p.kind is p.KEYWORD_ONLY and not any(x.startswith("*") for x in params):
            params.append("*")
        params.append(re.sub(r""": (['"])(.*?)\1(?= =|$)""", r": \2", str(p)))
    ret = "" if sig.return_annotation is inspect.Signature.empty else f" -> {str(sig.return_annotation).strip(chr(39))}"
    one = f"{name}({', '.join(params)}){ret}"
    text = one if len(one) <= 100 else f"{name}(\n" + "".join(f"    {p},\n" for p in params) + f"){ret}"
    return f"```python\n{text}\n```"


def entry(module: str, name: str) -> str:
    obj = getattr(importlib.import_module(module), name)
    kind = "class" if inspect.isclass(obj) else "function"
    out = [f"### `{name}`", "", f"*{kind} in `{module}`*", "", signature(name, obj), "", doc(obj), ""]
    if inspect.isclass(obj):
        for meth, fn in vars(obj).items():
            if meth.startswith("_") or not callable(getattr(obj, meth, None)) or not inspect.getdoc(fn):
                continue
            fn = getattr(obj, meth)
            out += [f"#### `{name}.{meth}`", "", signature(meth, fn).replace("(self, ", "(").replace("(self)", "()").replace("    self,\n", ""), "", doc(fn), ""]
    return "\n".join(out)


def fields_table(model) -> str:
    rows = ["| Field | Type | Default | Description |", "|---|---|---|---|"]
    for name, f in model.model_fields.items():
        if name == "prompt_files":
            continue
        default = "required" if f.is_required() else f"`{f.get_default(call_default_factory=True)!r}`"
        rows.append(f"| `{name}` | `{_type(f.annotation)}` | {default} | {f.description or ''} |")
    return "\n".join(rows)


def _type(annotation) -> str:
    t = annotation.__name__ if isinstance(annotation, type) else str(annotation)
    return re.sub(r"\b(typing|pathlib|ceu\.spec)\.", "", str(t)).replace(" | ", " or ")  # a pipe would end the table cell


def cli_help() -> str:
    from ceu.cli import _build_parser

    parser = _build_parser()
    out = ["```text", parser.format_help().strip(), "```", ""]
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    for name, p in sub.choices.items():
        if name == "bench":
            from ceu.bench.tier_a import main as bench_main

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
                bench_main(["-h"])
            text = buf.getvalue()
        else:
            text = p.format_help()
        out += [f"### `ceu {name}`", "", "```text", text.strip(), "```", ""]
        inner = [a for a in p._actions if a.__class__.__name__ == "_SubParsersAction"]
        for name2, p2 in (inner[0].choices.items() if inner else []):
            out += [f"#### `ceu {name} {name2}`", "", "```text", p2.format_help().strip(), "```", ""]
    return "\n".join(out)


def api_page() -> str:
    from ceu.spec import BackboneRef, RunSpec

    out = [
        "# API reference",
        "",
        "Generated from the code by `scripts/make_api_docs.py`. The settings of each method are in "
        "[Method settings](method-settings.md).",
        "",
        "## RunSpec",
        "",
        doc(RunSpec),
        "",
        fields_table(RunSpec),
        "",
        "`backbone` is a `BackboneRef`:",
        "",
        fields_table(BackboneRef),
        "",
    ]
    for title, spec in PYTHON_API.items():
        out += [f"## {title}", ""]
        for module, names in zip(spec[::2], spec[1::2]):
            out += [entry(module, n) for n in names]
    out += ["## Command line", "", cli_help()]
    return "\n".join(out).rstrip() + "\n"


def settings_page() -> str:
    from ceu.registry import default_registry_dir, get_method_module, load_registry

    out = [
        "# Method settings",
        "",
        "The `hparams` each method accepts in a RunSpec, with their defaults. Generated from each method's `HParams` "
        "by `scripts/make_api_docs.py`. The report of each method explains the values used in its paper.",
        "",
    ]
    for mid, e in sorted(load_registry(default_registry_dir()).items()):
        hp = get_method_module(mid).HParams
        out += [f"## {e.name} (`{mid}`)", "", f"[Report](repro/{mid}.md). Presets: {', '.join(f'`{p}`' for p in e.presets) or 'none'}.", ""]
        rows = ["| Setting | Type | Default |", "|---|---|---|"]
        for name, f in hp.model_fields.items():
            default = "required" if f.is_required() else repr(f.get_default(call_default_factory=True))
            default = default if len(default) <= 60 else default[:57] + "..."
            rows.append(f"| `{name}` | `{_type(f.annotation)}` | `{default.replace('|', '\\|')}` |")
        out += (rows if len(rows) > 2 else ["No settings."]) + [""]
    return "\n".join(out).rstrip() + "\n"


PAGES = {"docs/api.md": api_page, "docs/method-settings.md": settings_page}

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    for path, make in PAGES.items():
        (ROOT / path).write_text(make(), encoding="utf-8")
        print("wrote", path)
