"""Reproduce the five published Birds folds at each displayed ambiguity level."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from dic import Kernel, run
from evaluation import evaluate

METRICS = ("AP", "RL", "OE", "Cov", "AUC")
DATA = Path(__file__).parent / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/birds"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    settings = json.loads((DATA / "reference.json").read_text(encoding="utf8"))
    fit_results = []
    for case in ("birds_100", "birds_200"):
        with np.load(DATA / (case + ".npz"), allow_pickle=False) as inputs:
            X, S = inputs["X"], inputs["S"]
        rows = [row for row in settings if row["setting"] == case]
        if sorted(r["fold"] for r in rows) != list(range(1, 6)):
            raise ValueError(f"Incomplete reference folds for {case}")
        for row in rows:
            fold = row["fold"]
            test = (np.arange(len(X)) + 1) % 5 == fold - 1
            recipe = tuple(row[k] for k in ("index", "penalty", "eta_index"))
            scores, spec, _ = run(X[~test], S[~test], X[test], *recipe, Kernel(), fixed=True, check=True)
            if not np.all(np.isfinite(scores["full"])):
                raise ValueError(f"Nonfinite predictions in {case} fold {fold}")
            path = args.out / f"{case}_fold{fold}.npy"
            np.save(path, scores["full"], allow_pickle=False)
            fit_results.append((row, test, path))
            print(f"{case} fold {fold} fitted. Kernel {spec['kernel']}, factor {spec['factor']}, "
                  f"ridge {spec['ridge']:.6g}, eta {spec['eta']:.6g}", flush=True)

    # Open evaluation labels only after all predictions are finalized.
    truth = np.load(DATA / "evaluation_labels.npy", allow_pickle=False)
    metrics = []
    for row, test, path in fit_results:
        scores = np.load(path, allow_pickle=False)
        values = evaluate(scores, truth[test])
        expected = [float(row[k]) for k in METRICS]
        if not np.allclose(values, expected, atol=1e-10, rtol=0):
            raise ValueError(f"{row['setting']} fold {row['fold']} mismatch. Got {values}, expected {expected}")
        metrics.append(dict(setting=row["setting"], fold=row["fold"], **dict(zip(METRICS, values))))
    with (args.out / "folds.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    for case, paper in (("birds_100", ("61.59", "18.73")), ("birds_200", ("58.86", "18.81"))):
        group = [r for r in metrics if r["setting"] == case]
        summary = [f"{100 * statistics.mean(r[k] for r in group):.2f}" for k in METRICS]
        if tuple(summary[:2]) != paper:
            raise ValueError(f"{case} printed table mismatch")
        print(case, dict(zip(METRICS,summary)), "PASS")
    print("PASS. Ten fresh fits, 50 metric values and four printed entries verified.")


if __name__ == "__main__":
    main()
