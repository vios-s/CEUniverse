# MIT License — Copyright (c) 2026 CEUniverse authors
"""Build the documentation site from README.md and docs/.

    pip install zensical
    python scripts/build_site.py          # static site in build/site/site
    python scripts/build_site.py --serve  # preview on http://localhost:8000

The Markdown files stay written for GitHub. This script copies them into build/site/docs, cuts the README into pages,
and points every link at the matching page, or at the file on GitHub if the site has no page for it.
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

import site_charts  # scripts/site_charts.py

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "site"
GITHUB = "https://github.com/vios-s/CEUniverse"
FAMILIES = {
    "closed_form": "Closed-form edits",
    "finetune": "Fine-tuning",
    "gated_adapter": "Adapters",
    "inference_hook": "Inference-time hooks",
    "text_encoder": "Text-encoder edits",
}
REPO_ONLY = ["ranking-stability.md"]  # pages of docs/ that stay out of the website
# README sections (## headings) that become pages of their own
README_PAGES = {
    "getting-started.md": ("Getting started", ["Install", "Quick start"]),
    "methods.md": ("Methods and status", ["Methods and status"]),
    "evaluation.md": ("Evaluation and attacks", ["Evaluation and attacks"]),
    "licence.md": ("Licence and citation", ["Licence", "Citation"]),
}


def slug(title: str) -> str:
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def read(path: Path) -> str:
    """Read a page without the parts that are marked as not for the website."""
    return re.sub(r"<!-- repo-only -->.*?<!-- /repo-only -->\n?", "", path.read_text(encoding="utf-8"), flags=re.S)


def outside_code(text: str, fn) -> str:
    """Apply ``fn`` to the parts of ``text`` that are not fenced code."""
    parts = re.split(r"(^```.*?^```[^\n]*$)", text, flags=re.M | re.S)
    return "".join(p if i % 2 else fn(p) for i, p in enumerate(parts))


def for_site(text: str) -> str:
    """Turn GitHub-only Markdown (alerts, collapsed sections) into what the site generator understands."""
    def alert(m: re.Match) -> str:
        body = re.sub(r"^> ?", "", m[2], flags=re.M).strip()
        return f"!!! {'warning' if m[1] in ('WARNING', 'CAUTION') else 'note'} \"{m[1].capitalize()}\"\n\n" + re.sub(r"^(?=.)", "    ", body, flags=re.M) + "\n"

    def convert(t: str) -> str:
        t = re.sub(r"^> \[!(\w+)\]\n((?:>.*\n?)+)", alert, t, flags=re.M)
        t = re.sub(r"<details>\s*<summary><b>(.*?)</b>(.*?)</summary>", r"### \1\n\n\2", t)
        t = t.replace("</details>", "")
        return re.sub(r"^\((\d+)\): (\w)", lambda m: f"{m[1]} methods: {m[2]}", re.sub(r"^ (?=\(\d+\):)", "", t, flags=re.M), flags=re.M)

    return outside_code(text, convert)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="preview locally instead of building")
    args = ap.parse_args()

    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "docs", OUT / "docs", ignore=shutil.ignore_patterns(*REPO_ONLY))

    readme = read(ROOT / "README.md")
    intro, *rest = re.split(r"^## (?=\w)", readme, flags=re.M)
    sections = {s.split("\n", 1)[0].strip(): re.sub(r"<!--.*?-->", "", s.split("\n", 1)[1]).strip() + "\n" for s in rest}

    # site page -> (repo file its links are relative to, text)
    pages: dict[str, tuple[str, str]] = {}
    anchors: dict[str, str] = {}  # README heading -> page
    for page, (title, names) in README_PAGES.items():
        body = sections[names[0]] if len(names) == 1 else "\n".join(f"## {n}\n\n{sections[n]}" for n in names)
        pages[page] = ("README.md", f"# {title}\n\n{body}")
        for heading in names + re.findall(r"^#{3,} (.+)$", "".join(sections[n] for n in names), flags=re.M):
            anchors[slug(heading)] = page
    why = [f"## {n}\n\n{sections[n]}" for n in ("Why CEUniverse", "Highlights")]
    logo = "# ![CEUniverse](assets/logo-light.svg#only-light){ width=460 } ![](assets/logo-dark.svg#only-dark){ width=460 }\n"
    buttons = "[Get started](getting-started.md){ .md-button .md-button--primary } [See the methods](methods.md){ .md-button }\n"
    pages["index.md"] = ("README.md", "\n".join(["---\ntitle: CEUniverse\nhide: [toc]\n---\n", logo, intro.split("\n---\n", 1)[1].strip() + "\n", buttons, *why]))
    tracked = {p.relative_to(OUT / "docs").as_posix() for p in (OUT / "docs").rglob("*") if p.is_file()}
    for rel in sorted(t for t in tracked if t.endswith(".md")):
        pages[rel] = (f"docs/{rel}", read(ROOT / "docs" / rel))

    for page, (source, text) in pages.items():
        def link(m: re.Match) -> str:
            url, _, frag = m[2].partition("#")
            if re.match(r"[a-z]+:", url) or (page == "index.md" and url.startswith("assets/")) or url in pages and source == "README.md":
                return m[0]
            if not url:
                target = anchors.get(frag) if source == "README.md" else page
                return m[0] if target in (None, page) else f"{m[1]}({target}#{frag})"
            path = posixpath.normpath(posixpath.join(posixpath.dirname(source), url))
            if not (ROOT / path).exists():
                raise SystemExit(f"{source}: broken link {m[2]}")
            site = {"README.md": anchors.get(frag, "index.md")}.get(path, path.removeprefix("docs/") if path.startswith("docs/") else None)
            if path == "docs/repro":
                site = "methods.md"
            if site is None or not (site in pages or site in tracked):
                new = f"{GITHUB}/{'tree' if (ROOT / path).is_dir() else 'blob'}/main/{path}"
            else:
                new = posixpath.relpath(site, posixpath.dirname(page) or ".")
            return f"{m[1]}({new}{'#' + frag if frag else ''})"

        text = outside_code(for_site(text), lambda t: re.sub(r"(\]) ?\(([^)\s]+)\)", link, t))
        if page == "results.md":
            text = site_charts.fill(text)
        dest = OUT / "docs" / page
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")

    manifests = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "methods").glob("[!_]*.yaml"))]
    short = {i: re.sub(r" ?[†]| \(NC\)", "", n) for n, i in re.findall(r"^\| ([^|]+?) \| `(\w+)` \|", readme, flags=re.M)}
    reports = [
        {label: [{short[m["id"]]: f"repro/{m['id']}.md"} for m in sorted(manifests, key=lambda m: short[m["id"]].lower()) if m["family"] == fam]}
        for fam, label in FAMILIES.items()
    ]
    nav = [
        {"Home": "index.md"},
        {"Guides": [
            {"Getting started": "getting-started.md"}, {"Evaluation and attacks": "evaluation.md"},
            {"Adding a method": "adding_a_method.md"}, {"Architecture": "architecture.md"}, {"Licence and citation": "licence.md"},
        ]},
        {"Methods": [{"All methods": "methods.md"}, *reports]},
        {"Results": "results.md"},
        {"Reference": [{"API": "api.md"}, {"Method settings": "method-settings.md"}]},
    ]

    def toml(v) -> str:
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{json.dumps(k)} = {toml(x)}" for k, x in v.items()) + " }"
        return "[" + ", ".join(map(toml, v)) + "]" if isinstance(v, list) else json.dumps(v, ensure_ascii=False)

    config = (ROOT / "docs" / "zensical.toml").read_text(encoding="utf-8")
    (OUT / "zensical.toml").write_text(config.replace("nav = []", f"nav = {toml(nav)}"), encoding="utf-8")
    (OUT / "docs" / "zensical.toml").unlink()
    cmd = ["serve"] if args.serve else ["build", "--clean", "--strict"]
    raise SystemExit(subprocess.call([sys.executable, "-m", "zensical", *cmd], cwd=OUT))


if __name__ == "__main__":
    main()
