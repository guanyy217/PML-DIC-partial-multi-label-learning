"""Check whether the empty-set convention changes Coverage ranks in Fig. 2.

Data files contain fold means and aggregate label counts only. The model
and the archived fold scores remain unchanged. No external packages needed.
"""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def alternatives(coverage, total, empty, labels):
    """Return normalized fold means for rank zero, zero loss and omission."""
    if not (0 <= empty < total and labels > 0 and math.isfinite(coverage)):
        raise ValueError("Need a finite score and at least one nonempty example")
    # With an empty label set, (last relevant rank - 1) / q equals -1/q.
    zero_loss = coverage + empty / (total * labels)
    omit = zero_loss * total / (total - empty)
    if not -1e-12 <= omit <= 1 - 1 / labels + 1e-12:
        raise ValueError("Inconsistent score and sample counts")
    return coverage, zero_loss, omit


def rank_signature(values):
    """Compare all pairwise orders, including exact ties."""
    methods = sorted(values)
    return tuple((values[a] > values[b]) - (values[a] < values[b])
                 for a in methods for b in methods if a < b)


def check(counts, scores):
    lookup = {}
    for r in counts:
        key = (r["setting"], int(r["fold"]))
        if key in lookup:
            raise ValueError("Duplicate fold counts")
        lookup[key] = tuple(int(r[k]) for k in ("examples", "empty", "labels"))
    seen = set()
    by_setting = defaultdict(lambda: defaultdict(list))
    for r in scores:
        key = (r["setting"], int(r["fold"]))
        entry = (*key, r["method"])
        if key not in lookup or entry in seen:
            raise ValueError("Unmatched or duplicate score")
        seen.add(entry)
        by_setting[key[0]][r["method"]].append(
            alternatives(float(r["Cov"]), *lookup[key]))
    methods = {x[-1] for x in seen}
    wanted = {(setting, fold, method) for setting in by_setting
              for fold in range(1, 6) for method in methods}
    if (seen != wanted or set(lookup) != {x[:2] for x in seen}
            or len(methods) != 8 or "PML-DIC" not in methods or len(by_setting) != 29):
        raise ValueError("Expected 29 settings, 8 methods and 5 folds")
    summary = {}
    for setting, data in by_setting.items():
        # Apply the convention per fold, then average five folds equally.
        results = [{name: statistics.mean(x[i] for x in folds)
                    for name, folds in data.items()} for i in range(3)]
        if len({rank_signature(v) for v in results}) != 1:
            raise ValueError(f"Coverage ordering changed for {setting}")
        summary[setting] = [v["PML-DIC"] * 100 for v in results]
    return summary


def main():
    counts = rows(ROOT / "data/coverage_counts.csv")
    scores = rows(ROOT / "figures/data/scores_by_fold.csv")
    result = check(counts, scores)
    print("Setting       rank zero (%)   zero loss (%)   omit empty (%)")
    for name in ("birds_100", "birds_200"):
        print(f"{name:12}" + "".join(f"{v:16.2f}" for v in result[name]))
    print(f"PASS. All eight methods retain their Coverage ranks in all {len(result)} settings.")


if __name__ == "__main__":
    main()
