"""Aggregate multi-seed rhetorical-role results into one table.

Expects the layout produced by ``dalm.finetune.run_rr``:

    <logdir>/<exp_name>/seed_<s>/predict_results.json

Prints mean +/- std over seeds per experiment, and (optionally) a Welch t-test
of each experiment against a chosen baseline.

Usage
-----
python -m dalm.eval.aggregate --logdir logs/rr --baseline baseline
python -m dalm.eval.aggregate --logdir logs/rr --to-csv > results.csv
"""
import argparse
import json
import logging
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

METRICS = ["predict_weighted-f1", "predict_macro-f1", "predict_micro-f1", "predict_accuracy"]
SHORT = {
    "predict_weighted-f1": "wF1",
    "predict_macro-f1": "mF1",
    "predict_micro-f1": "microF1",
    "predict_accuracy": "acc",
}


def collect(logdir):
    scores = defaultdict(lambda: defaultdict(list))
    for fn in glob(str(Path(logdir) / "*" / "seed_*" / "predict_results.json")):
        exp = Path(fn).parent.parent.name
        data = json.loads(Path(fn).read_text())
        for m in METRICS:
            if m in data:
                scores[exp][m].append(data[m])
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logdir", default="logs/rr")
    p.add_argument("--baseline", default=None, help="exp_name to test significance against")
    p.add_argument("--to-csv", action="store_true")
    p.add_argument("--round", type=int, default=2)
    args = p.parse_args()

    scores = collect(args.logdir)
    if not scores:
        raise SystemExit(f"no predict_results.json under {args.logdir}/*/seed_*/")

    pct = lambda xs: np.array(xs) * 100  # noqa: E731

    baseline_vals = None
    if args.baseline and args.baseline in scores:
        baseline_vals = {m: pct(scores[args.baseline][m]) for m in METRICS if scores[args.baseline][m]}

    rows = []
    for exp in sorted(scores):
        row = {"experiment": exp, "n_seeds": len(next(iter(scores[exp].values())))}
        for m in METRICS:
            vals = scores[exp].get(m)
            if not vals:
                continue
            vals = pct(vals)
            cell = f"{vals.mean():.{args.round}f} ± {vals.std():.{args.round}f}"
            if baseline_vals is not None and m in baseline_vals and exp != args.baseline:
                from scipy.stats import ttest_ind

                _, pval = ttest_ind(baseline_vals[m], vals, equal_var=False)
                if pval < 0.01:
                    cell += " ††"
                elif pval < 0.05:
                    cell += " †"
            row[SHORT[m]] = cell
        rows.append(row)

    try:
        import pandas as pd

        df = pd.DataFrame(rows).set_index("experiment")
        print(df.to_csv() if args.to_csv else df.to_string())
    except ImportError:
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
