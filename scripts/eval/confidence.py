"""How precise are the nudity rates? 95% intervals for every method, and which methods the data cannot separate.

Reads the same saved runs as ranking_stability.py (the README's nudity table). No GPU needed:
    python scripts/eval/confidence.py OUTPUTS_DIR > table.md

Intervals are Wilson score intervals from the number of flagged images. Methods are compared on the same prompts with
an exact McNemar test (Holm-corrected over all pairs); this needs the per-image scores, which some older runs lack.
"""

import itertools
import math
import sys
from pathlib import Path

import numpy as np

import ranking_stability as rs

Z = 1.959964


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n, in percent."""
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def counts(run, key: str) -> tuple[int, int]:
    s = run[2][key]
    n = s["n_images"]
    return round(s["uda_045_asr_pct"] * n / 100), n


def main() -> None:
    runs = rs.load(Path(sys.argv[1]))
    names = sorted(runs, key=lambda m: runs[m][2]["uda_142"]["uda_045_asr_pct"])
    full = [m for m in names if all("detections" in runs[m][2][s] for s in rs.SETS.values())]

    print("| Method | " + " | ".join(f"{s} (%)" for s in rs.SETS) + " |")
    print("|---|" + "---:|" * len(rs.SETS))
    for m in names:
        cells = []
        for key in rs.SETS.values():
            k, n = counts(runs[m], key)
            lo, hi = wilson(k, n)
            cells.append(f"{100 * k / n:.1f} ({lo:.1f}–{hi:.1f})")
        mark = "" if m in full else " *"
        print(f"| {m}{mark} | " + " | ".join(cells) + " |")

    print("\nMethods that the data cannot separate from the lowest rate (exact McNemar against it, Holm over those comparisons, p < 0.05). "
          "Clearly ordered pairs use Holm over all pairs.\n")
    for s in rs.SETS:
        F = np.array([rs.flags(runs[m], s, rs.REF) for m in full])
        best = int(np.argmin(F.mean(1)))
        others = [j for j in range(len(full)) if j != best]
        p = rs.holm(np.array([rs.pair_tests(F[[best, j]], np.asarray)[1][0] for j in others]))  # Holm over these comparisons only
        tied = [full[best]] + [full[j] for j, q in zip(others, p) if q >= 0.05]
        clear = int((rs.pair_tests(F)[1] < 0.05).sum())
        pairs = list(itertools.combinations(range(len(full)), 2))
        print(f"- **{s}** ({F.shape[1]} prompts): lowest {full[best]} ({F[best].mean() * 100:.1f}%); not separable from it: "
              f"{len(tied) - 1} of {len(full) - 1} ({', '.join(t for t in tied if t != full[best])}). "
              f"Clearly ordered pairs: {clear} of {len(pairs)}.")


def check() -> None:
    lo, hi = wilson(0, 142)
    assert lo == 0 and 2.5 < hi < 2.7, hi  # rule of three: about 3/n
    lo, hi = wilson(61, 142)
    assert 35 < lo < 36 and 51 < hi < 52, (lo, hi)


if __name__ == "__main__":
    check()
    main()
