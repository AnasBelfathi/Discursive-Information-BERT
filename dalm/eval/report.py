"""Chapter-ready read of the RR fine-tuning results.

For each axis found under --logdir (continual/flat, scratch/flat, ... —
HiBERT is skipped by default, it is not currently reliable, see --include-hibert):

  1. the full stats table: wF1/mF1/accuracy (mean +/- std, range across seeds),
     paired significance vs the (default, none) baseline (same 5 seeds on both
     sides -> paired t-test, more powerful than an unpaired test here),
     and which seed is *representative* (its wF1 closest to the cell's mean —
     the one to point to for a confusion matrix / qualitative example);
  2. the two effect sizes that answer the research question (position
     embedding, discursive masking);
  3. a per-rhetorical-role breakdown, baseline cell vs. best cell, pooled over
     all 5 seeds (5x support) — which roles actually move;
  4. a short generated narrative in French, numbers included, to lift
     straight into the write-up.

Usage
-----
python -m dalm.eval.report --logdir results/jeanzay/logs/rr
python -m dalm.eval.report --logdir results/jeanzay/logs/rr --to-markdown > resultats.md
python -m dalm.eval.report --logdir results/jeanzay/logs/rr --include-hibert
"""
import argparse
import json
import re
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from dalm.data.rr_dataset import RR_LABELS

POS_ORDER = ["none", "absolute", "normalized", "quantile"]
STRAT_ORDER = ["default", "tfidf", "metadiscourse"]
STRAT_LABEL = {"default": "random", "tfidf": "topic (tf-idf)", "metadiscourse": "genre (méta-discours)"}
FAMILIES = {
    ("flat", "continual"): "Continual — modèle flat (BERT-SentPos)",
    ("flat", "scratch"): "Scratch — modèle flat (BERT-SentPos)",
}
HIBERT_FAMILIES = {
    ("hibert", "continual"): "Continual — HiBERT (hiérarchique)",
    ("hibert", "scratch"): "Scratch — HiBERT",
}

_NAME_RE = re.compile(r"^(hibert-)?(scratch-)?([a-z]+)__pos-([a-z]+)(?:-w\d+)?$")


def parse_exp_name(name: str):
    m = _NAME_RE.match(name)
    if not m:
        return None
    arch = "hibert" if m.group(1) else "flat"
    training = "scratch" if m.group(2) else "continual"
    return arch, training, m.group(3), m.group(4)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_family(logdir, arch, training):
    """{(masking, position): {"exp": name, "seeds": {seed_num: predict_results dict}}}"""
    cells = {}
    for exp_dir in sorted(Path(logdir).glob("*")):
        if not exp_dir.is_dir():
            continue
        parsed = parse_exp_name(exp_dir.name)
        if not parsed or parsed[0] != arch or parsed[1] != training:
            continue
        _, _, strat, pos = parsed
        seeds = {}
        for f in sorted(exp_dir.glob("seed_*/predict_results.json")):
            seed_num = int(f.parent.name.split("_")[1])
            seeds[seed_num] = json.loads(f.read_text())
        if seeds:
            cells[(strat, pos)] = {"exp": exp_dir.name, "seeds": seeds}
    return cells


def cell_array(cell, metric):
    seeds = sorted(cell["seeds"])
    return seeds, np.array([cell["seeds"][s][metric] for s in seeds]) * 100


def representative_seed(cell, metric="predict_weighted-f1"):
    seeds, vals = cell_array(cell, metric)
    mean = vals.mean()
    idx = int(np.argmin(np.abs(vals - mean)))
    return seeds[idx], vals[idx], mean


def paired_pvalue(cell_a, cell_b, metric="predict_weighted-f1"):
    seeds_a, vals_a = cell_array(cell_a, metric)
    seeds_b, vals_b = cell_array(cell_b, metric)
    common = sorted(set(seeds_a) & set(seeds_b))
    if len(common) < 2:
        return None
    a = np.array([cell_a["seeds"][s][metric] for s in common]) * 100
    b = np.array([cell_b["seeds"][s][metric] for s in common]) * 100
    if np.allclose(a, b):
        return 1.0
    _, p = ttest_rel(a, b)
    return float(p)


def stars(p):
    if p is None:
        return ""
    if p < 0.01:
        return " ††"
    if p < 0.05:
        return " †"
    return ""


def pooled_gold_pred(logdir, exp):
    golds, preds = [], []
    for fn in glob(str(Path(logdir) / exp / "seed_*" / "predictions.jsonl")):
        with open(fn) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                golds.append(r["gold_label"])
                preds.append(r["pred_label"])
    return golds, preds


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def build_table(cells, baseline_key=("default", "none")):
    baseline_cell = cells.get(baseline_key)
    rows = []
    for (strat, pos), cell in cells.items():
        seeds, wf1 = cell_array(cell, "predict_weighted-f1")
        _, mf1 = cell_array(cell, "predict_macro-f1")
        rep_seed, rep_val, _ = representative_seed(cell)
        p = paired_pvalue(baseline_cell, cell) if baseline_cell and cell is not baseline_cell else None
        rows.append(
            {
                "masking": strat,
                "position": pos,
                "n_seeds": len(seeds),
                "wF1_mean": wf1.mean(), "wF1_std": wf1.std(),
                "wF1_min": wf1.min(), "wF1_max": wf1.max(),
                "mF1_mean": mf1.mean(), "mF1_std": mf1.std(),
                "mF1_min": mf1.min(), "mF1_max": mf1.max(),
                "sig": stars(p), "p_value": p,
                "rep_seed": rep_seed, "rep_wF1": rep_val,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["masking"] = pd.Categorical(df["masking"], [s for s in STRAT_ORDER if s in df["masking"].values])
    df["position"] = pd.Categorical(df["position"], [p for p in POS_ORDER if p in df["position"].values])
    return df.sort_values(["masking", "position"]).reset_index(drop=True)


def effect_sizes(df):
    piv = df.pivot(index="masking", columns="position", values="wF1_mean")
    pos_effect = {}
    if "none" in piv.columns:
        for strat in piv.index:
            others = [piv.loc[strat, p] for p in POS_ORDER[1:] if p in piv.columns]
            if others and not pd.isna(piv.loc[strat, "none"]):
                pos_effect[strat] = float(np.mean(others) - piv.loc[strat, "none"])
    mask_effect = {}
    if "default" in piv.index:
        for strat in piv.index:
            if strat == "default":
                continue
            deltas = [
                piv.loc[strat, p] - piv.loc["default", p]
                for p in piv.columns
                if not pd.isna(piv.loc[strat, p]) and not pd.isna(piv.loc["default", p])
            ]
            if deltas:
                mask_effect[strat] = float(np.mean(deltas))
    return pos_effect, mask_effect


def masking_delta_table(cells):
    """For every (position, seed), masking strategy vs default at the SAME
    position and seed -> isolates the masking effect from the position effect
    entirely (matched pair, no confound). Sorted by delta descending: the top
    rows are the best individual (seed, position) examples of selective
    masking beating random masking."""
    rows = []
    for pos in POS_ORDER:
        base_cell = cells.get(("default", pos))
        if not base_cell:
            continue
        for strat in STRAT_ORDER:
            if strat == "default":
                continue
            cell = cells.get((strat, pos))
            if not cell:
                continue
            common = sorted(set(cell["seeds"]) & set(base_cell["seeds"]))
            for s in common:
                wf1_m = cell["seeds"][s]["predict_weighted-f1"] * 100
                wf1_d = base_cell["seeds"][s]["predict_weighted-f1"] * 100
                mf1_m = cell["seeds"][s]["predict_macro-f1"] * 100
                mf1_d = base_cell["seeds"][s]["predict_macro-f1"] * 100
                rows.append(
                    {
                        "masking": strat,
                        "position": pos,
                        "seed": s,
                        "wF1_masking": round(wf1_m, 2),
                        "wF1_default": round(wf1_d, 2),
                        "delta_wF1": round(wf1_m - wf1_d, 2),
                        "mF1_masking": round(mf1_m, 2),
                        "mF1_default": round(mf1_d, 2),
                        "delta_mF1": round(mf1_m - mf1_d, 2),
                    }
                )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("delta_wF1", ascending=False).reset_index(drop=True)
    return df


def masking_significance_at(cells, position="none"):
    """The cleanest test of the masking research question: selective masking
    vs. random, at a FIXED position scheme (default: pos-none, so no position
    embedding is involved on either side at all) -- paired t-test over the
    matching 5 seeds, on both wF1 and mF1."""
    base_cell = cells.get(("default", position))
    if not base_cell:
        return pd.DataFrame()
    rows = []
    for strat in STRAT_ORDER:
        if strat == "default":
            continue
        cell = cells.get((strat, position))
        if not cell:
            continue
        _, wf1_m = cell_array(cell, "predict_weighted-f1")
        _, wf1_d = cell_array(base_cell, "predict_weighted-f1")
        _, mf1_m = cell_array(cell, "predict_macro-f1")
        _, mf1_d = cell_array(base_cell, "predict_macro-f1")
        p_w = paired_pvalue(base_cell, cell, "predict_weighted-f1")
        p_m = paired_pvalue(base_cell, cell, "predict_macro-f1")
        rows.append(
            {
                "masking": strat,
                "position": position,
                "wF1_masking": wf1_m.mean(), "wF1_default": wf1_d.mean(),
                "delta_wF1": wf1_m.mean() - wf1_d.mean(),
                "p_wF1": p_w, "sig_wF1": stars(p_w).strip(),
                "mF1_masking": mf1_m.mean(), "mF1_default": mf1_d.mean(),
                "delta_mF1": mf1_m.mean() - mf1_d.mean(),
                "p_mF1": p_m, "sig_mF1": stars(p_m).strip(),
            }
        )
    return pd.DataFrame(rows)


def masking_significance_narrative(sig_df, position="none"):
    if sig_df.empty:
        return ""
    pos_txt = "sans embedding de position (pos-none)" if position == "none" else f"à position={position}"
    lines = [
        "",
        f"**Significativité du masquage sélectif vs random, {pos_txt} — test t apparié (5 seeds)**",
        "",
    ]
    for r in sig_df.itertuples():
        p_w_txt = "n/a" if r.p_wF1 is None else f"p={r.p_wF1:.3f}{(' (' + r.sig_wF1 + ')') if r.sig_wF1 else ''}"
        p_m_txt = "n/a" if r.p_mF1 is None else f"p={r.p_mF1:.3f}{(' (' + r.sig_mF1 + ')') if r.sig_mF1 else ''}"
        lines.append(
            f"- {STRAT_LABEL.get(r.masking, r.masking)} vs random : "
            f"wF1 {r.wF1_masking:.2f} vs {r.wF1_default:.2f} (Δ={r.delta_wF1:+.2f}, {p_w_txt}) ; "
            f"mF1 {r.mF1_masking:.2f} vs {r.mF1_default:.2f} (Δ={r.delta_mF1:+.2f}, {p_m_txt})."
        )
    any_sig = (sig_df["p_wF1"].fillna(1) < 0.05).any() or (sig_df["p_mF1"].fillna(1) < 0.05).any()
    lines.append(
        "- "
        + (
            "Au moins une comparaison est significative (p<0.05) : l'avantage du masquage sélectif "
            "sans position est réel, quoique modeste."
            if any_sig
            else "Aucune comparaison n'atteint p<0.05 avec 5 seeds : on ne peut pas rejeter l'hypothèse "
            "que le masquage sélectif seul (sans position) n'apporte pas d'avantage par rapport au random."
        )
    )
    return "\n".join(lines)


def per_label_table(logdir, exp_baseline, exp_best):
    from sklearn.metrics import precision_recall_fscore_support

    g0, p0 = pooled_gold_pred(logdir, exp_baseline)
    g1, p1 = pooled_gold_pred(logdir, exp_best)
    if not g0 or not g1:
        return None
    _, _, f1_0, sup0 = precision_recall_fscore_support(g0, p0, labels=RR_LABELS, zero_division=0)
    _, _, f1_1, sup1 = precision_recall_fscore_support(g1, p1, labels=RR_LABELS, zero_division=0)
    df = pd.DataFrame(
        {
            "role": RR_LABELS,
            "support (x5 seeds)": sup0,
            "F1_baseline": f1_0 * 100,
            "F1_best": f1_1 * 100,
        }
    )
    df["delta"] = df["F1_best"] - df["F1_baseline"]
    return df.sort_values("delta", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def format_main_table(df):
    disp = df.copy()
    disp["wF1"] = disp.apply(
        lambda r: f"{r.wF1_mean:.2f} ± {r.wF1_std:.2f} [{r.wF1_min:.2f}, {r.wF1_max:.2f}]{r.sig}", axis=1
    )
    disp["mF1"] = disp.apply(
        lambda r: f"{r.mF1_mean:.2f} ± {r.mF1_std:.2f} [{r.mF1_min:.2f}, {r.mF1_max:.2f}]", axis=1
    )
    disp["seed représentatif"] = disp.apply(lambda r: f"seed_{r.rep_seed} (wF1={r.rep_wF1:.2f})", axis=1)
    return disp[["masking", "position", "n_seeds", "wF1", "mF1", "seed représentatif"]]


def to_markdown_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def narrative(df, label, logdir, cells):
    pos_effect, mask_effect = effect_sizes(df)
    lines = [f"**{label}**", ""]

    if pos_effect:
        vals = list(pos_effect.values())
        lines.append(
            f"- Embedding de position de phrase : **{np.mean(vals):+.1f} pts wF1** en moyenne "
            f"(entre {min(vals):+.1f} et {max(vals):+.1f} selon la stratégie de masquage)."
        )
    for strat, delta in mask_effect.items():
        lines.append(
            f"- Masquage {STRAT_LABEL.get(strat, strat)} vs random : **{delta:+.1f} pts wF1** "
            f"en moyenne sur les schémas de position testés."
        )

    if df.empty:
        return "\n".join(lines)

    baseline_row = df[(df["masking"] == "default") & (df["position"] == "none")]
    best_row = df.loc[df["wF1_mean"].idxmax()]
    p = best_row["p_value"]
    sig_txt = "p<0.01" if p is not None and p < 0.01 else ("p<0.05" if p is not None and p < 0.05 else (f"p={p:.3f}" if p is not None else "n/a"))
    lines.append(
        f"- Meilleure cellule : masquage **{best_row['masking']}** + position **{best_row['position']}** "
        f"(wF1={best_row['wF1_mean']:.2f}, mF1={best_row['mF1_mean']:.2f}, "
        f"vs baseline (test t apparié, 5 seeds) : {sig_txt})."
    )
    if not baseline_row.empty:
        b = baseline_row.iloc[0]
        lines.append(
            f"- Seed représentatif à citer : baseline = `{cells[('default','none')]['exp']}/seed_{b.rep_seed}` "
            f"(wF1={b.rep_wF1:.2f}) ; meilleure cellule = `{cells[(best_row['masking'], best_row['position'])]['exp']}"
            f"/seed_{best_row.rep_seed}` (wF1={best_row.rep_wF1:.2f}) — matrices de confusion à récupérer dans "
            f"leurs `classification_report.txt`."
        )

    plt = per_label_table(logdir, cells[("default", "none")]["exp"], cells[(best_row["masking"], best_row["position"])]["exp"])
    if plt is not None:
        gainers = plt.head(3)
        losers = plt.tail(3)
        lines.append(
            "- Rôles rhétoriques les plus améliorés (baseline -> meilleure cellule, poolé sur 5 seeds) : "
            + ", ".join(f"{r.role} {r.F1_baseline:.0f}→{r.F1_best:.0f} ({r.delta:+.0f})" for r in gainers.itertuples())
        )
        if (losers["delta"] < 0).any():
            lines.append(
                "- Rôles qui reculent ou stagnent : "
                + ", ".join(
                    f"{r.role} {r.F1_baseline:.0f}→{r.F1_best:.0f} ({r.delta:+.0f})"
                    for r in losers.itertuples()
                    if r.delta < 0
                )
            )

    mdf = masking_delta_table(cells)
    extra = masking_delta_narrative(mdf)
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def masking_delta_narrative(mdf):
    """Not the cherry-picked best case: for each masking strategy, the effect
    averaged over all (position, seed) pairs, and the single (position, seed)
    row whose delta is closest to that average — the one representative
    example to show, not the luckiest one."""
    if mdf.empty:
        return ""
    lines = ["", "**Masquage sélectif vs random : effet moyen et seed représentatif, par stratégie**", ""]
    for strat in [s for s in STRAT_ORDER if s in mdf["masking"].unique()]:
        sub = mdf[mdf["masking"] == strat]
        mean_w, mean_m = sub["delta_wF1"].mean(), sub["delta_mF1"].mean()
        rep = sub.loc[(sub["delta_wF1"] - mean_w).abs().idxmin()]
        lines.append(
            f"- **{STRAT_LABEL.get(strat, strat)}** : effet moyen sur {len(sub)} couples (position, seed) = "
            f"{mean_w:+.2f} pt wF1, {mean_m:+.2f} pt mF1. "
            f"Seed représentatif à montrer : seed_{rep.seed} @ pos-{rep.position} "
            f"(wF1 {rep.wF1_masking:.2f} vs {rep.wF1_default:.2f}, Δ={rep.delta_wF1:+.2f} ; "
            f"mF1 {rep.mF1_masking:.2f} vs {rep.mF1_default:.2f}, Δ={rep.delta_mF1:+.2f})."
        )
    n_pos_w = (mdf["delta_wF1"] > 0).sum()
    n_pos_m = (mdf["delta_mF1"] > 0).sum()
    lines.append(
        f"- Sur les {len(mdf)} couples (masquage, position, seed) comparés : "
        f"{n_pos_w} favorisent le masquage sélectif en wF1, {n_pos_m} en mF1."
    )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", default="logs/rr")
    ap.add_argument("--to-markdown", action="store_true")
    ap.add_argument("--include-hibert", action="store_true",
                     help="also show HiBERT axes (off by default: not currently reliable)")
    args = ap.parse_args()

    families = dict(FAMILIES)
    if args.include_hibert:
        families.update(HIBERT_FAMILIES)

    md = args.to_markdown
    any_shown = False
    for (arch, training), label in families.items():
        cells = load_family(args.logdir, arch, training)
        if not cells:
            continue
        df = build_table(cells)
        if df.empty:
            continue
        any_shown = True

        if md:
            print(f"\n## {label}\n")
            print(to_markdown_table(format_main_table(df)))
            print()
            print(narrative(df, label, args.logdir, cells))
            sig_df = masking_significance_at(cells, position="none")
            if not sig_df.empty:
                print(masking_significance_narrative(sig_df, position="none"))
            plt = per_label_table(
                args.logdir, cells[("default", "none")]["exp"],
                cells[tuple(df.loc[df["wF1_mean"].idxmax(), ["masking", "position"]])]["exp"],
            )
            if plt is not None:
                print("\n### Détail par rôle rhétorique (baseline vs meilleure cellule)\n")
                print(to_markdown_table(plt.round(1)))
            mdf = masking_delta_table(cells)
            if not mdf.empty:
                print("\n### Masquage sélectif vs random, par (position, seed) — tous les couples\n")
                print(to_markdown_table(mdf))
        else:
            print(f"\n{'=' * 90}\n{label}\n{'=' * 90}")
            print(format_main_table(df).to_string(index=False))
            print()
            print(narrative(df, label, args.logdir, cells).replace("**", "").replace("`", ""))
            sig_df = masking_significance_at(cells, position="none")
            if not sig_df.empty:
                print(masking_significance_narrative(sig_df, position="none").replace("**", ""))
            plt = per_label_table(
                args.logdir, cells[("default", "none")]["exp"],
                cells[tuple(df.loc[df["wF1_mean"].idxmax(), ["masking", "position"]])]["exp"],
            )
            if plt is not None:
                print("\n--- Détail par rôle rhétorique (baseline vs meilleure cellule) ---")
                print(plt.round(1).to_string(index=False))
            mdf = masking_delta_table(cells)
            if not mdf.empty:
                print("\n--- Masquage sélectif vs random, par (position, seed) — tous les couples ---")
                print(mdf.to_string(index=False))

    if not any_shown:
        raise SystemExit(f"no predict_results.json under {args.logdir}/*/seed_*/ (or only HiBERT: pass --include-hibert)")


if __name__ == "__main__":
    main()
