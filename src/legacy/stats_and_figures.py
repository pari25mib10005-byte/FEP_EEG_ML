"""
FEP EEG - GROUP STATISTICS, EXPERIMENT MATRIX AND FIGURES  (Review 2)

1. Subject-level group comparison (Psychosis vs Control) for each feature:
   Mann-Whitney U, rank-biserial effect size, Holm correction.
   Each person contributes ONE value (mean over windows; repeat sessions merged).
2. Experiment matrix: collects every results/ml_*/model_results.csv into one table.
3. Figures (results/figures/):
   fig_feature_boxplots.png       relative band powers + RMS by group
   fig_effect_sizes.png           rank-biserial effect size per feature
   fig_model_comparison.png       subject-level balanced accuracy + AUC per experiment
   fig_permutation_null.png       null distribution vs observed (final run)
   fig_feature_importance.png     RF importances (final run)
   fig_window_sensitivity.png     2 s vs 5 s (if both present)

Usage:
    python src/stats_and_figures.py --features results/features_global_w5s_avgref.csv --final results/ml_final
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

ID_COLS = {"subject_id", "type", "window", "ptp_max_uV"}


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="per-window global feature CSV")
    ap.add_argument("--final", default=None, help="folder of the final ML run (for null + importance plots)")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ------------------------------------------------------------------ statistics
    df = pd.read_csv(a.features)
    feat_cols = [c for c in df.columns if c not in ID_COLS]
    df["person"] = df["subject_id"].astype(str).str.replace(r"A$", "", regex=True)
    subj = df.groupby("person").agg({**{c: "mean" for c in feat_cols}, "type": "first"}).reset_index()
    pos = subj[subj["type"] == "Psychosis"]
    neg = subj[subj["type"] != "Psychosis"]
    print(f"subject-level table: {len(subj)} people ({len(pos)} Psychosis, {len(neg)} Control)")

    rows = []
    for c in feat_cols:
        u, p = mannwhitneyu(pos[c], neg[c], alternative="two-sided")
        rb = 2 * u / (len(pos) * len(neg)) - 1          # rank-biserial: + = higher in Psychosis
        rows.append({"feature": c, "psychosis_median": pos[c].median(), "control_median": neg[c].median(),
                     "U": u, "p_raw": p, "rank_biserial": rb})
    stats = pd.DataFrame(rows)
    stats["p_holm"] = holm(stats["p_raw"])
    stats = stats.sort_values("p_raw")
    stats.to_csv(os.path.join(a.out, "group_statistics.csv"), index=False)
    print("\ngroup comparison (Mann-Whitney U, Holm-corrected):")
    print(stats[["feature", "psychosis_median", "control_median", "rank_biserial", "p_raw", "p_holm"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # effect-size figure
    s = stats.sort_values("rank_biserial")
    plt.figure(figsize=(7, 5))
    colors = ["#d9534f" if p < 0.05 else "#999999" for p in s["p_holm"]]
    plt.barh(s["feature"], s["rank_biserial"], color=colors)
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel("Rank-biserial effect size  (+ = higher in Psychosis)")
    plt.title("Psychosis vs Control, subject level\n(red = significant after Holm correction)")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_effect_sizes.png"), dpi=150); plt.close()

    # boxplots
    show = [c for c in ["delta_relative", "theta_relative", "alpha_relative", "beta_relative",
                        "gamma_relative", "rms"] if c in feat_cols]
    fig, axes = plt.subplots(1, len(show), figsize=(2.6 * len(show), 4))
    for ax, c in zip(np.atleast_1d(axes), show):
        ax.boxplot([neg[c], pos[c]], tick_labels=["Control", "Psychosis"], widths=0.6)
        for i, grp in enumerate([neg[c], pos[c]], start=1):
            ax.scatter(np.random.normal(i, 0.05, len(grp)), grp, s=8, alpha=0.5)
        prow = stats.set_index("feature").loc[c]
        ax.set_title(f"{c}\np={prow['p_raw']:.3f} (Holm {prow['p_holm']:.3f})", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_feature_boxplots.png"), dpi=150); plt.close()

    # ------------------------------------------------------------------ experiment matrix
    frames = []
    for f in sorted(glob.glob(os.path.join(a.results_root, "ml_*", "model_results.csv"))):
        r = pd.read_csv(f)
        r.insert(0, "experiment", os.path.basename(os.path.dirname(f)))
        ptxt = os.path.join(os.path.dirname(f), "permutation_test.txt")
        if os.path.exists(ptxt):
            kv = dict(line.strip().split("=", 1) for line in open(ptxt) if "=" in line)
            r["perm_model"], r["perm_p"] = kv.get("model"), float(kv.get("p_value", "nan"))
        frames.append(r)
    if frames:
        matrix = pd.concat(frames, ignore_index=True)
        matrix.to_csv(os.path.join(a.out, "experiment_matrix.csv"), index=False)
        subj_lvl = matrix[matrix["level"] == "subject"]
        print("\nexperiment matrix (subject level):")
        print(subj_lvl[["experiment", "model", "balanced_acc", "roc_auc", "perm_p"]]
              .to_string(index=False))

        piv_acc = subj_lvl.pivot(index="experiment", columns="model", values="balanced_acc")
        piv_auc = subj_lvl.pivot(index="experiment", columns="model", values="roc_auc")
        fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(piv_acc) + 2.5))
        piv_acc.plot.barh(ax=axes[0], width=0.8); axes[0].axvline(0.5, color="k", ls="--", lw=0.8)
        axes[0].set_xlim(0.3, 0.9); axes[0].set_title("Subject-level balanced accuracy"); axes[0].set_xlabel("")
        piv_auc.plot.barh(ax=axes[1], width=0.8); axes[1].axvline(0.5, color="k", ls="--", lw=0.8)
        axes[1].set_xlim(0.3, 0.9); axes[1].set_title("Subject-level ROC-AUC"); axes[1].set_xlabel("")
        axes[1].set_ylabel(""); axes[1].legend(fontsize=7); axes[0].legend().remove()
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_model_comparison.png"), dpi=150); plt.close()

        # window sensitivity
        w = subj_lvl[subj_lvl["experiment"].isin(["ml_avgref", "ml_avgref_w2"])]
        if w["experiment"].nunique() == 2:
            w = w.assign(window=w["experiment"].map({"ml_avgref": "5 s", "ml_avgref_w2": "2 s"}))
            w.pivot(index="model", columns="window", values="balanced_acc").plot.bar(figsize=(6, 4), rot=0)
            plt.axhline(0.5, color="k", ls="--", lw=0.8); plt.ylim(0.3, 0.9)
            plt.ylabel("Subject-level balanced accuracy"); plt.title("Window-length sensitivity")
            plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_window_sensitivity.png"), dpi=150); plt.close()

    # ------------------------------------------------------------------ final-run figures
    if a.final and os.path.isdir(a.final):
        nulls = glob.glob(os.path.join(a.final, "permutation_null_*.csv"))
        if nulls:
            null = pd.read_csv(nulls[0]).iloc[:, 0]
            kv = dict(line.strip().split("=", 1) for line in open(os.path.join(a.final, "permutation_test.txt")))
            obs = float(kv["observed_subject_balanced_acc"])
            plt.figure(figsize=(6, 4))
            plt.hist(null, bins=25, color="#bbbbbb", edgecolor="w")
            plt.axvline(obs, color="#d9534f", lw=2, label=f"observed = {obs:.3f}\np = {float(kv['p_value']):.3f}")
            plt.xlabel("Subject-level balanced accuracy under shuffled labels")
            plt.ylabel("count"); plt.title(f"Permutation test, {kv['model']} ({kv['n_permutations']} permutations)")
            plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(a.out, "fig_permutation_null.png"), dpi=150); plt.close()
        imp = os.path.join(a.final, "feature_importance_RandomForest.csv")
        if os.path.exists(imp):
            s = pd.read_csv(imp, index_col=0).iloc[:, 0].sort_values()
            plt.figure(figsize=(6, 4.5)); plt.barh(s.index, s.values)
            plt.xlabel("Random Forest importance (Gini)"); plt.title("Feature importance, final model")
            plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_feature_importance.png"), dpi=150); plt.close()

    print("\nfigures written to", a.out)


if __name__ == "__main__":
    main()
