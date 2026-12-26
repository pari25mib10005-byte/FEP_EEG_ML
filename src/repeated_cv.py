"""
FEP EEG - REPEATED PERSON-LEVEL CV + BOOTSTRAP CONFIDENCE INTERVALS + PERMUTATION TEST

Why: a single 5-fold split gives a number that moves by +/-0.03-0.05 with the shuffle
seed (see leakage_demo.py). This script reports the result you can defend:

  1. Repeated CV      R repeats of StratifiedGroupKFold grouped by PERSON
                      (sub-2174 and sub-2174A = same person), each with a new seed.
                      -> mean +/- SD of person-level balanced accuracy and AUC.
  2. Bootstrap CI     every person gets one out-of-fold probability per repeat; these
                      are averaged over repeats, then PERSONS are resampled with
                      replacement (default 2000x) -> 95 % CI for balanced accuracy,
                      AUC, sensitivity and specificity.
  3. Permutation test diagnosis labels are shuffled ACROSS PERSONS and the whole
                      repeated-CV procedure is re-run -> p-value for the chosen model
                      (statistic = mean person-level balanced accuracy over repeats).
  4. Paired comparison (optional, 2+ inputs, e.g. baseline vs ICA): the same seeds
                      and the same persons are used for every input, so the per-repeat
                      difference and a paired person bootstrap give a CI for the gain.

Scaling / PCA are fitted inside the training folds (same pipeline as train_models_v2.py).

Usage:
    # one feature set
    python src/repeated_cv.py --inputs results/features_global_w5s_avgref.csv --names baseline
    # baseline vs ICA-cleaned, paired
    python src/repeated_cv.py --inputs results/features_global_w5s_avgref.csv results/ica/features_global_w5s.csv ^
                              --names baseline ica --out results/repeated_cv
    # quicker run while testing
    python src/repeated_cv.py --inputs results/features_global_w5s_avgref.csv --repeats 5 --permutations 20
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_v2 import ID_COLS, POSITIVE, TIME_KEYS, build_models, make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True, help="one or more per-window feature CSVs")
    p.add_argument("--names", nargs="+", default=None, help="short label per input")
    p.add_argument("--out", default="results/repeated_cv")
    p.add_argument("--models", nargs="+", default=None,
                   help="subset, e.g. LogisticRegression RandomForest (default: all)")
    p.add_argument("--features", choices=["all", "time", "freq"], default="all")
    p.add_argument("--feature-regex", default=None,
                   help="keep only feature columns matching this regex, e.g. \"alpha|aperiodic\"")
    p.add_argument("--pca", type=int, default=None)
    p.add_argument("--ptp-reject", type=float, default=None, help="drop windows > this uV p-t-p")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--permutations", type=int, default=200,
                   help="0 to skip. Each permutation re-runs --perm-repeats CV repeats")
    p.add_argument("--perm-repeats", type=int, default=3,
                   help="repeats per permutation (observed statistic uses the same number)")
    p.add_argument("--perm-model", default=None,
                   help="model for the permutation test (default: best mean bal-acc)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# --------------------------------------------------------------------------- data
def load(path, feature_set, ptp_reject, regex=None):
    df = pd.read_csv(path)
    if ptp_reject is not None and "ptp_max_uV" in df:
        df = df[df["ptp_max_uV"] <= ptp_reject].reset_index(drop=True)
    cols = [c for c in df.columns if c not in ID_COLS]
    if feature_set == "time":
        cols = [c for c in cols if c.split("__")[-1] in TIME_KEYS]
    elif feature_set == "freq":
        cols = [c for c in cols if c.split("__")[-1] not in TIME_KEYS]
    if regex:
        import re
        cols = [c for c in cols if re.search(regex, c)]
        if not cols:
            sys.exit(f"--feature-regex {regex!r} matched no columns in {path}")
    X = df[cols].to_numpy(float)
    y = (df["type"] == POSITIVE).astype(int).to_numpy()
    person = df["subject_id"].astype(str).str.replace(r"A$", "", regex=True).to_numpy()
    return X, y, person


# --------------------------------------------------------------------------- CV
def person_probs(model, pca, X, y, person, folds, seed):
    """One CV repeat -> out-of-fold probability per person (mean over that person's windows)."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    prob = np.zeros(len(y))
    for tr, te in cv.split(X, y, person):
        pipe = make_pipeline(model, pca)
        pipe.fit(X[tr], y[tr])
        prob[te] = pipe.predict_proba(X[te])[:, 1]
    return pd.Series(prob).groupby(person).mean()


def person_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
    return {"bal_acc": balanced_accuracy_score(y_true, pred),
            "auc": roc_auc_score(y_true, prob) if len(set(y_true)) > 1 else np.nan,
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan}


def bootstrap_ci(y, prob, n, rng, prob_b=None):
    """Person-resampling bootstrap; with prob_b gives the CI of (metric_a - metric_b)."""
    stats = []
    idx_all = np.arange(len(y))
    for _ in range(n):
        idx = rng.choice(idx_all, len(idx_all), replace=True)
        if len(set(y[idx])) < 2:
            continue
        m = person_metrics(y[idx], prob[idx])
        if prob_b is not None:
            mb = person_metrics(y[idx], prob_b[idx])
            m = {k: m[k] - mb[k] for k in m}
        stats.append(m)
    s = pd.DataFrame(stats)
    return {k: (np.nanpercentile(s[k], 2.5), np.nanpercentile(s[k], 97.5)) for k in s}


def fmt(v, ci):
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


# --------------------------------------------------------------------------- main
def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = a.names or [os.path.splitext(os.path.basename(p))[0] for p in a.inputs]
    if len(names) != len(a.inputs):
        sys.exit("--names must have one entry per --inputs")
    rng = np.random.RandomState(a.seed)
    seeds = [a.seed + r for r in range(a.repeats)]

    data = {n: load(p, a.features, a.ptp_reject, a.feature_regex) for n, p in zip(names, a.inputs)}
    all_models = list(build_models(a.seed))
    models = a.models or all_models
    bad = set(models) - set(all_models)
    if bad:
        sys.exit(f"unknown model(s) {bad}; choose from {all_models}")

    repeat_rows, summary_rows, avg_probs, truth = [], [], {}, {}
    for name in names:
        X, y, person = data[name]
        y_person = pd.Series(y).groupby(person).first()
        truth[name] = y_person
        print(f"\n### {name}: windows={len(y)} features={X.shape[1]} persons={len(y_person)} "
              f"({POSITIVE}={int(y_person.sum())}, other={int((y_person == 0).sum())}) "
              f"| {a.repeats} x {a.folds}-fold person-level CV")
        for m in models:
            t0 = time.time()
            per_repeat = []
            for r, s in enumerate(seeds):
                pp = person_probs(build_models(s)[m], a.pca, X, y, person, a.folds, s)
                per_repeat.append(pp)
                repeat_rows.append({"input": name, "model": m, "repeat": r, "seed": s,
                                    **person_metrics(y_person.loc[pp.index].to_numpy(),
                                                     pp.to_numpy())})
            mean_prob = pd.concat(per_repeat, axis=1).mean(axis=1).loc[y_person.index]
            avg_probs[(name, m)] = mean_prob
            rr = pd.DataFrame([r for r in repeat_rows if r["input"] == name and r["model"] == m])
            point = person_metrics(y_person.to_numpy(), mean_prob.to_numpy())
            ci = bootstrap_ci(y_person.to_numpy(), mean_prob.to_numpy(), a.bootstrap, rng)
            row = {"input": name, "model": m,
                   "bal_acc_mean_over_repeats": rr["bal_acc"].mean(),
                   "bal_acc_sd_over_repeats": rr["bal_acc"].std(),
                   "bal_acc_min_repeat": rr["bal_acc"].min(),
                   "bal_acc_max_repeat": rr["bal_acc"].max(),
                   "auc_mean_over_repeats": rr["auc"].mean(),
                   "auc_sd_over_repeats": rr["auc"].std()}
            for k in ("bal_acc", "auc", "sensitivity", "specificity"):
                row[f"{k}_pooled"] = point[k]
                row[f"{k}_ci_low"], row[f"{k}_ci_high"] = ci[k]
            summary_rows.append(row)
            print(f"  {m:26s} bal-acc {rr['bal_acc'].mean():.3f} ± {rr['bal_acc'].std():.3f} "
                  f"(range {rr['bal_acc'].min():.3f}-{rr['bal_acc'].max():.3f}) | "
                  f"AUC {rr['auc'].mean():.3f} ± {rr['auc'].std():.3f} | pooled 95% CI "
                  f"bal-acc {fmt(point['bal_acc'], ci['bal_acc'])}, "
                  f"AUC {fmt(point['auc'], ci['auc'])}  [{time.time() - t0:.0f}s]")

    reps = pd.DataFrame(repeat_rows)
    reps.round(4).to_csv(os.path.join(a.out, "repeats.csv"), index=False)
    summ = pd.DataFrame(summary_rows)
    summ.round(4).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    probs_df = pd.DataFrame({f"{n}|{m}": p for (n, m), p in avg_probs.items()})
    probs_df.insert(0, "is_" + POSITIVE.lower(), truth[names[0]].reindex(probs_df.index))
    probs_df.round(4).to_csv(os.path.join(a.out, "person_probabilities.csv"),
                             index_label="person")

    # ---- paired comparison of inputs (same seeds, same persons)
    if len(names) > 1:
        base = names[0]
        comp_rows = []
        print(f"\n### paired comparison vs '{base}'")
        for other in names[1:]:
            common = truth[base].index.intersection(truth[other].index)
            if len(common) < len(truth[base]):
                print(f"  note: {other} has {len(common)}/{len(truth[base])} persons in common")
            yc = truth[base].loc[common].to_numpy()
            for m in models:
                d = (reps.query("input == @other and model == @m").set_index("repeat")["bal_acc"]
                     - reps.query("input == @base and model == @m").set_index("repeat")["bal_acc"])
                pa = avg_probs[(other, m)].loc[common].to_numpy()
                pb = avg_probs[(base, m)].loc[common].to_numpy()
                ci = bootstrap_ci(yc, pa, a.bootstrap, rng, prob_b=pb)
                pt = {k: person_metrics(yc, pa)[k] - person_metrics(yc, pb)[k] for k in ci}
                comp_rows.append({"comparison": f"{other} - {base}", "model": m,
                                  "bal_acc_diff_mean_over_repeats": d.mean(),
                                  "repeats_where_better": int((d > 0).sum()),
                                  "n_repeats": len(d),
                                  "bal_acc_diff_pooled": pt["bal_acc"],
                                  "bal_acc_diff_ci_low": ci["bal_acc"][0],
                                  "bal_acc_diff_ci_high": ci["bal_acc"][1],
                                  "auc_diff_pooled": pt["auc"],
                                  "auc_diff_ci_low": ci["auc"][0],
                                  "auc_diff_ci_high": ci["auc"][1]})
                print(f"  {m:26s} {other} - {base}: bal-acc {d.mean():+.3f} "
                      f"(better in {(d > 0).sum()}/{len(d)} repeats), pooled "
                      f"{fmt(pt['bal_acc'], ci['bal_acc'])}; AUC {fmt(pt['auc'], ci['auc'])}")
        pd.DataFrame(comp_rows).round(4).to_csv(os.path.join(a.out, "comparison.csv"), index=False)

    # ---- figure: distribution over repeats
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(models) * len(names) ** 0.6, 4.2))
    pos, ticks, labels, k = [], [], [], 0
    palette = ["#4f81bd", "#e8a33d", "#9bbb59", "#8064a2"]
    for i, m in enumerate(models):
        for j, n in enumerate(names):
            v = reps.query("input == @n and model == @m")["bal_acc"].to_numpy()
            x = i * (len(names) + 1) + j
            bp = ax.boxplot(v, positions=[x], widths=0.7, patch_artist=True, showfliers=False)
            bp["boxes"][0].set_facecolor(palette[j % len(palette)])
            ax.scatter(np.full(len(v), x) + rng.uniform(-0.15, 0.15, len(v)), v, s=8,
                       color="k", alpha=0.5, zorder=3)
        ticks.append(i * (len(names) + 1) + (len(names) - 1) / 2)
        labels.append(m)
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xticks(ticks, labels, fontsize=9)
    ax.set_ylabel("Person-level balanced accuracy")
    ax.set_title(f"{a.repeats} repeats of {a.folds}-fold person-level CV", fontsize=10)
    if len(names) > 1:
        from matplotlib.patches import Patch
        ax.legend([Patch(color=palette[j % len(palette)]) for j in range(len(names))], names,
                  fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "repeated_cv_balacc.png"), dpi=160)
    plt.close(fig)

    # ---- permutation test
    if a.permutations > 0:
        lines = []
        for name in names:
            X, y, person = data[name]
            sub = summ[summ["input"] == name]
            pm = a.perm_model or sub.loc[sub["bal_acc_mean_over_repeats"].idxmax(), "model"]
            pseeds = seeds[:a.perm_repeats]
            y_person = truth[name]

            def stat(y_win):
                yp = pd.Series(y_win).groupby(person).first()
                vals = []
                for s in pseeds:
                    pp = person_probs(build_models(s)[pm], a.pca, X, y_win, person, a.folds, s)
                    vals.append(balanced_accuracy_score(yp.loc[pp.index], pp >= 0.5))
                return float(np.mean(vals))

            t0 = time.time()
            observed = stat(y)
            ids = y_person.index.to_numpy()
            null = []
            for b in range(a.permutations):
                perm = dict(zip(ids, rng.permutation(y_person.to_numpy())))
                null.append(stat(np.array([perm[p] for p in person])))
                if b == 0:
                    est = (time.time() - t0) / 2 * a.permutations
                    print(f"\npermutation test [{name}, {pm}]: ~{est / 60:.0f} min "
                          f"for {a.permutations} permutations")
            null = np.array(null)
            p = (np.sum(null >= observed) + 1) / (len(null) + 1)
            line = (f"input={name} model={pm} statistic=mean person bal-acc over "
                    f"{len(pseeds)} repeats observed={observed:.4f} null_mean={null.mean():.4f} "
                    f"null_sd={null.std():.4f} null_95th={np.percentile(null, 95):.4f} "
                    f"n_perm={len(null)} p={p:.4f}")
            print("  " + line)
            lines.append(line)
            pd.DataFrame({"null_bal_acc": null}).to_csv(
                os.path.join(a.out, f"permutation_null_{name}_{pm}.csv"), index=False)
        with open(os.path.join(a.out, "permutation_test.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")

    print("\noutputs written to", a.out)


if __name__ == "__main__":
    main()
