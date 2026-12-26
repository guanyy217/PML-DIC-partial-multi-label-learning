"""Compute the plotted quantities from fold scores and validation arrays."""
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range


METRICS = ["AP", "RL", "OE", "Cov", "AUC"]
METHODS = [
    "PARTICLE-VLS", "PML³ER", "PML-NI", "NLR", "PML-LENFN",
    "FastGRAIL", "Schirn", "PML-DIC",
]
OUR = "PML-DIC"
HIGHER = {"AP", "AUC"}
TASKS = ["birds", "yeast", "Corel5k", "bibtex", "Corel16k001", "delicious"]
NATIVE = ["YeastBP", "YeastCC", "YeastMF", "music_emotion", "music_style"]
RATIOS = ["50", "100", "150", "200"]
KEYS = ["bibtex", "rcv1subset1_top944", "enron"]
PARAMETERS = ["bandwidth", "penalty", "exponent"]


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"group": str})


def write_table(rows, path):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    # Use round-trip doubles, not the rounded numbers printed in the figures.
    frame.to_csv(path, index=False, float_format="%.17g", encoding="utf-8")
    return frame


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ranking(data: Path, out: Path):
    """Figure 2. One observation per method and setting after averaging folds."""
    raw = read_table(data / "scores_by_fold.csv")
    expected = {(f"{name}_{rate}", name, rate) for name in TASKS for rate in RATIOS}
    expected |= {(name, name, "native") for name in NATIVE}
    ids = list(zip(raw.setting, raw.dataset, raw.group))
    require(set(ids) == expected, "Inconsistent settings or dataset codes")
    require(set(raw.method) == set(METHODS), "Wrong method set")
    require(set(raw.fold) == {1, 2, 3, 4, 5}, "Unexpected fold ids")
    require(len(raw) == len(expected) * len(METHODS) * 5, "Incomplete grid")
    require(not raw.duplicated(["setting", "fold", "method"]).any(), "Duplicate fold")
    require(np.isfinite(raw[METRICS].to_numpy()).all(), "Non-finite score")
    # The original aggregation uses percentage units before groupby.mean().
    raw.loc[:, METRICS] = raw[METRICS].to_numpy() * 100.0
    indices = ["setting", "group", "dataset", "method"]
    avg = raw.groupby(indices, as_index=False, sort=True)[METRICS].mean()
    avg = avg[["setting", "dataset", "group", "method", *METRICS]]
    write_table(avg, out / "rank_inputs.csv")

    n, k = len(expected), len(METHODS)
    cd = studentized_range.ppf(0.95, k, np.inf) * sqrt(k * (k + 1) / (12 * n))
    cells, summary = [], []
    for metric in METRICS:
        wide = avg.pivot(index="setting", columns="method", values=metric)[METHODS]
        values = wide.to_numpy()
        # Ties are averaged within a setting, before taking the mean across settings.
        order = rankdata(-values if metric in HIGHER else values, axis=1, method="average")
        ranks = order.mean(axis=0)
        stat, p = friedmanchisquare(*values.T)
        for i, setting in enumerate(wide.index):
            for j, method in enumerate(METHODS):
                cells.append(dict(setting=setting, metric=metric, method=method,
                                  score_percent=values[i, j], rank=order[i, j]))
        for j, method in enumerate(METHODS):
            gap = ranks[j] - ranks[METHODS.index(OUR)]
            summary.append(dict(n=n, metric=metric, method=method, rank=ranks[j],
                                p=p, stat=stat, cd=cd, diff=gap,
                                significant=bool(abs(gap) > cd and p < 0.05)))
    write_table(cells, out / "setting_ranks.csv")
    stats = write_table(summary, out / "stats.csv")
    return avg, stats


def validation(data: Path, out: Path):
    """Figure 3. Normalize inside each outer fold, then average the profiles."""
    grid = json.loads((data / "grid.json").read_text(encoding="utf-8"))
    gates, ridge, exponents = grid["GATE"], grid["RIDGE"], grid["EXP"]
    # Only G has five plotted bandwidths. All eight kernels compete in stage 1.
    bw = sorted((np.log2(factor), i) for i, (kind, factor) in enumerate(gates)
                if kind == "G")
    reg = sorted((np.log2(value), i) for i, value in enumerate(ridge)
                 if value is not None)
    eta = sorted((v, i) for i, v in enumerate(exponents))
    axes = [bw, reg, eta]
    require([len(x) for x in axes] == [5, 7, 9], "Grid dimensions changed")
    with np.load(data / "search.npz", allow_pickle=False) as z:
        groups = z["groups"].tolist()
        datasets = z["datasets"].tolist()
        folds = z["outer_fold"].tolist()
        inner = z["inner_fold"].tolist()
        kernel, completed = z["kernel"], z["completed"]
        selected, nval = z["selected"], z["nval"]
    require(groups == ["100", "200"] and datasets == KEYS, "Unknown series")
    require(folds == [1, 2, 3, 4, 5], "Missing outer folds")
    require(inner == [[j for j in folds if j != f] for f in folds], "Bad inner folds")
    require(kernel.shape == (2, 3, 5, 4, 8, 8), "Bad kernel array")
    require(completed.shape == (2, 3, 5, 4, 9), "Bad exponent array")
    require(np.isfinite(kernel).all() and np.isfinite(completed).all(), "Bad utility")
    totals, choices, components, profiles = [], [], [], []
    for i, group in enumerate(groups):
        for k, dataset in enumerate(datasets):
            series = [[] for _ in axes]
            for fi, fold in enumerate(folds):
                common = dict(group=group, dataset=dataset, fold=fold)
                a = kernel[i, k, fi].sum(axis=0)
                b = completed[i, k, fi].sum(axis=0)
                require(a.max() > 0 and b.max() > 0, "Undefined stage normalization")
                # Choose in storage order, not display order. The first tied maximum wins.
                gi, ri = divmod(int(a.argmax()), len(ridge))
                ei = int(b.argmax())
                require([gi, ri, ei] == selected[i, k, fi].tolist(),
                        f"Saved choice disagrees with utilities: {common}")
                choices.append(dict(**common, gate=gi, penalty=ri, eta_index=ei,
                                    family=gates[gi][0], factor=gates[gi][1],
                                    ridge="adaptive" if ridge[ri] is None else ridge[ri],
                                    exponent=exponents[ei], nval=nval[i, k, fi]))
                for u, v in np.ndindex(a.shape):
                    totals.append(dict(**common, stage="kernel", gate=u, penalty=v,
                                       eta_index="", utility=a[u, v]))
                for u in range(len(b)):
                    totals.append(dict(**common, stage="completed", gate=gi, penalty=ri,
                                       eta_index=u, utility=b[u]))
                numerators = [a.max(axis=1), a.max(axis=0), b]
                denominators = [a.max(), a.max(), b.max()]
                for j, axis in enumerate(axes):
                    order = [idx for _, idx in axis]
                    top = numerators[j][order]
                    ratio = top / denominators[j]
                    series[j].append(ratio)
                    for l, (x, idx) in enumerate(axis):
                        components.append(dict(**common, parameter=PARAMETERS[j], x=x,
                                               grid_index=idx, numerator=top[l],
                                               denominator=denominators[j], y=100 * ratio[l]))
            for j, axis in enumerate(axes):
                y = np.mean(series[j], axis=0) * 100
                for l, (x, _) in enumerate(axis):
                    profiles.append(dict(group=group, dataset=dataset,
                                         parameter=PARAMETERS[j], x=x, y=y[l]))
    write_table(totals, out / "search_totals.csv")
    write_table(choices, out / "selected.csv")
    write_table(components, out / "profiles_by_fold.csv")
    return write_table(profiles, out / "profiles.csv")


def compare(data, avg, stats, profiles):
    """Reference files are read only here, after all plotted data were computed."""
    tasks = [
        ("rank_inputs", avg, ["setting", "dataset", "group", "method"], METRICS),
        ("stats", stats, ["metric", "method"], ["n", "rank", "p", "stat", "cd", "diff"]),
        ("profiles", profiles, ["group", "dataset", "parameter", "x"], ["y"]),
    ]
    errors = {}
    for name, actual, keys, columns in tasks:
        expected = read_table(data / "reference" / f"{name}.csv")
        left = actual.set_index(keys, verify_integrity=True).sort_index()
        right = expected.set_index(keys, verify_integrity=True).sort_index()
        require(left.index.tolist() == right.index.tolist(), f"Unexpected rows in {name}")
        if name == "stats":
            require(left.significant.tolist() == right.significant.tolist(),
                    "Nominal Nemenyi comparisons differ")
        errors[name] = {"rows": len(left)}
        for col in columns:
            a, b = left[col].to_numpy(float), right[col].to_numpy(float)
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=0 if col == "p" else 1e-12,
                                       err_msg=f"{name}.{col}")
            errors[name][col] = float(np.max(np.abs(a - b)))
    return errors
