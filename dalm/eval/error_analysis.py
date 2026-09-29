"""Per-instance error analysis from ``predictions.jsonl``.

For one experiment: confusion matrix + per-label P/R/F1 (pooled over seeds).
For two experiments: McNemar test on the paired correct/incorrect outcomes
(same instances, e.g. baseline vs combined).

Usage
-----
python -m dalm.eval.error_analysis --logdir logs/rr --exp combined
python -m dalm.eval.error_analysis --logdir logs/rr --exp combined --vs baseline
"""
import argparse
import json
from glob import glob
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from dalm.data.rr_dataset import RR_LABELS


def load_predictions(logdir, exp):
    """Return {seed: {(doc_id, sent_index): row}}."""
    per_seed = {}
    for fn in sorted(glob(str(Path(logdir) / exp / "seed_*" / "predictions.jsonl"))):
        seed = Path(fn).parent.name
        rows = {}
        with open(fn) as f:
            for line in f:
                r = json.loads(line)
                rows[(r["doc_id"], r["sent_index"])] = r
        per_seed[seed] = rows
    if not per_seed:
        raise SystemExit(f"no predictions.jsonl under {logdir}/{exp}/seed_*/")
    return per_seed


def single(per_seed):
    gold, pred = [], []
    for rows in per_seed.values():
        for r in rows.values():
            gold.append(r["gold"])
            pred.append(r["pred"])
    labels = sorted(set(gold) | set(pred))
    names = [RR_LABELS[i] for i in labels]
    print(f"pooled over {len(per_seed)} seed(s), {len(gold)} instances\n")
    print(classification_report(gold, pred, labels=labels, target_names=names, zero_division=0))
    print("confusion matrix (rows = gold, cols = pred):")
    cm = confusion_matrix(gold, pred, labels=labels)
    header = "        " + " ".join(f"{n[:6]:>6}" for n in names)
    print(header)
    for n, row in zip(names, cm):
        print(f"{n[:7]:>7} " + " ".join(f"{v:>6}" for v in row))


def mcnemar(a_seed, b_seed):
    """Paired test per seed, averaged. b = 'a correct, b wrong', c = opposite."""
    from scipy.stats import binomtest

    print(f"McNemar: {len(a_seed)} seed(s), instances shared per seed\n")
    for sa, sb in zip(sorted(a_seed), sorted(b_seed)):
        ra, rb = a_seed[sa], b_seed[sb]
        keys = ra.keys() & rb.keys()
        b = sum(1 for k in keys if ra[k]["correct"] and not rb[k]["correct"])
        c = sum(1 for k in keys if not ra[k]["correct"] and rb[k]["correct"])
        n = b + c
        p = binomtest(b, n, 0.5).pvalue if n else 1.0
        print(f"  {sa}: exp1_only_correct={b}  exp2_only_correct={c}  p={p:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", default="logs/rr")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--vs", default=None, help="second experiment for McNemar")
    args = ap.parse_args()

    a = load_predictions(args.logdir, args.exp)
    if args.vs:
        b = load_predictions(args.logdir, args.vs)
        mcnemar(a, b)
    else:
        single(a)


if __name__ == "__main__":
    main()
