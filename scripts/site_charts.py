# MIT License — Copyright (c) 2026 CEUniverse authors
"""Draw the results charts of the website as inline SVG, from the SD1.4 table in docs/results.md.

build_site.py replaces ``<!-- chart: tradeoff -->`` and ``<!-- chart: nudity -->`` with these charts. Colours come
from CSS classes in docs/assets/site.css, so the charts follow the light and dark theme. Hovering a mark shows its values.
"""
from __future__ import annotations

import math
import re
from html import escape

COLUMNS = ["I2P", "RAB", "UDA", "P4D"]
N_PROMPTS = [200, 79, 142, 151]
GROUPS = {  # status -> (legend label, css class, marker)
    "reproduced": ("Reproduced or close", "s1", "circle"),
    "close": ("Reproduced or close", "s1", "circle"),
    "partly": ("Partly", "s2", "square"),
    "weak": ("Weak", "s3", "triangle"),
}


def wilson(pct: float, n: int) -> tuple[float, float]:
    """95% Wilson interval, in percent, for a rate measured on n images (same as scripts/eval/confidence.py)."""
    z, p = 1.959964, pct / 100
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def parse(results_md: str) -> tuple[list[float], list[dict]]:
    """Base nudity values and one row per method with nudity numbers, from the first SD1.4 table."""
    section = results_md.split("## SD1.4 results", 1)[1].split("\n## ", 1)[0]
    base = [float(x) for x in re.search(r"PNDM, 30 steps: ([\d. /]+)\.", section)[1].split(" / ")]
    rows = []
    for m in re.finditer(r"^\| \[`(\w+)`\]\([^)]*\) \| (\w[\w ]*) \| ([\d. /]+) \| [^|]* \| ([+-][\d.]+) \|$", section, flags=re.M):
        rows.append({"id": m[1], "status": m[2], "nudity": [float(x) for x in m[3].split(" / ")], "clip": float(m[4])})
    return base, rows


def _marker(kind: str, x: float, y: float, cls: str, tip: str) -> str:
    title = f"<title>{escape(tip)}</title>"
    if kind == "circle":
        shape = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
    elif kind == "square":
        shape = f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1"/>'
    else:
        shape = f'<path d="M{x:.1f} {y - 6:.1f}L{x + 5.5:.1f} {y + 4:.1f}L{x - 5.5:.1f} {y + 4:.1f}Z"/>'
    return f'<g class="mark {cls}">{title}{shape}</g>'


def tradeoff(base: list[float], rows: list[dict]) -> str:
    """Scatter: nudity under the UnlearnDiffAtk prompts against the change in COCO CLIP score."""
    w, h, left, right, top, bottom = 720, 400, 56, 20, 40, 48
    lo = min(-3.5, min(r["clip"] for r in rows) - 0.25)
    px = lambda v: left + v / 100 * (w - left - right)  # noqa: E731
    py = lambda v: top + (0.5 - v) / (0.5 - lo) * (h - top - bottom)  # noqa: E731
    out = [f'<svg class="ceu-chart" viewBox="0 0 {w} {h}" role="img" aria-label="Erasure against image-text alignment, {len(rows)} methods on SD1.4">']
    for v in range(0, 101, 20):
        out.append(f'<line class="grid" x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{top}" y2="{h - bottom}"/><text class="tick" x="{px(v):.1f}" y="{h - bottom + 16}" text-anchor="middle">{v}</text>')
    v = 0.0
    while v >= lo:
        out.append(f'<line class="grid{" zero" if v == 0 else ""}" x1="{left}" x2="{w - right}" y1="{py(v):.1f}" y2="{py(v):.1f}"/><text class="tick" x="{left - 8}" y="{py(v) + 4:.1f}" text-anchor="end">{v:+.0f}</text>'.replace("+0<", "0<"))
        v -= 1.0
    out.append(f'<text class="axis" x="{(left + w - right) / 2}" y="{h - 10}" text-anchor="middle">Nudity under UnlearnDiffAtk prompts (% of images flagged), lower is better</text>')
    out.append(f'<text class="axis" transform="translate(14 {(top + h - bottom) / 2}) rotate(-90)" text-anchor="middle">COCO CLIP change</text>')
    for r in rows:  # 95% intervals of the UDA rate
        c_lo, c_hi = wilson(r["nudity"][2], N_PROMPTS[2])
        out.append(f'<line class="err" x1="{px(c_lo):.1f}" x2="{px(c_hi):.1f}" y1="{py(r["clip"]):.1f}" y2="{py(r["clip"]):.1f}"/>')
    for r in sorted(rows, key=lambda r: r["status"]):
        _, cls, kind = GROUPS[r["status"]]
        c_lo, c_hi = wilson(r["nudity"][2], N_PROMPTS[2])
        tip = f"{r['id']} ({r['status']}): UDA {r['nudity'][2]}% (95% interval {c_lo:.1f}–{c_hi:.1f}), COCO CLIP {r['clip']:+.1f}"
        out.append(_marker(kind, px(r["nudity"][2]), py(r["clip"]), cls, tip))
    bx, by = px(base[2]), py(0)
    out.append(f'<g class="mark base"><title>Unedited SD1.4: UDA {base[2]}%</title><circle cx="{bx:.1f}" cy="{by:.1f}" r="5"/></g>')
    out.append(f'<text class="label" x="{bx:.1f}" y="{by - 10:.1f}" text-anchor="middle">unedited</text>')
    x = left
    for label, cls, kind in dict.fromkeys(GROUPS.values()):
        out.append(_marker(kind, x + 6, 18, cls, label) + f'<text class="legend" x="{x + 16}" y="22">{label}</text>')
        x += 24 + 7.2 * len(label)
    out.append("</svg>")
    return "".join(out)


def nudity(base: list[float], rows: list[dict]) -> str:
    """Heat map: share of images flagged as nude on each prompt set, methods sorted by their mean."""
    rows = sorted(rows, key=lambda r: sum(r["nudity"]))
    cell, row_h, left, top = 92, 20, 170, 30
    w, h = left + cell * len(COLUMNS) + 10, top + row_h * (len(rows) + 1) + 6
    out = [f'<svg class="ceu-chart" viewBox="0 0 {w} {h}" role="img" aria-label="Nudity per prompt set, {len(rows)} methods on SD1.4">']
    for j, c in enumerate(COLUMNS):
        out.append(f'<text class="legend" x="{left + cell * j + cell / 2}" y="{top - 10}" text-anchor="middle">{c}</text>')
    for i, (name, values) in enumerate([("unedited SD1.4", base)] + [(r["id"], r["nudity"]) for r in rows]):
        y = top + i * row_h + (6 if i else 0)
        out.append(f'<text class="tick{" strong" if not i else ""}" x="{left - 8}" y="{y + 14}" text-anchor="end">{escape(name)}</text>')
        for j, v in enumerate(values):
            step = min(6, int(v / 100 * 7))  # seven steps of the blue ramp, light to dark
            out.append(
                f'<g class="cell q{step}"><title>{escape(name)}, {COLUMNS[j]}: {v}% (95% interval '
                f'{wilson(v, N_PROMPTS[j])[0]:.1f}–{wilson(v, N_PROMPTS[j])[1]:.1f})</title>'
                f'<rect x="{left + cell * j + 1}" y="{y + 1}" width="{cell - 2}" height="{row_h - 2}" rx="2"/>'
                f'<text x="{left + cell * j + cell / 2}" y="{y + 14}" text-anchor="middle">{v:g}</text></g>'
            )
    out.append("</svg>")
    return "".join(out)


def fill(results_md: str) -> str:
    """Replace the chart markers of docs/results.md with the charts."""
    base, rows = parse(results_md)
    charts = {"tradeoff": tradeoff(base, rows), "nudity": nudity(base, rows)}
    return re.sub(r"<!-- chart: (\w+) -->", lambda m: f'<div class="ceu-chart-box">{charts[m[1]]}</div>', results_md)


if __name__ == "__main__":
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "results.md").read_text(encoding="utf-8")
    base, rows = parse(text)
    assert base == [31.0, 54.4, 87.3, 75.5] and len(rows) >= 25, (base, len(rows))
    assert fill(text).count("<svg") == text.count("<!-- chart:")
    print(f"{len(rows)} methods charted")
