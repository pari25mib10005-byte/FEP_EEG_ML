"""
FEP EEG - PARTICIPANT-LEVEL FEATURE MATRIX + LOGISTIC REGRESSION BASELINE

1. Feature matrix: ONE ROW PER PARTICIPANT (77 rows)
   - input: per-window features from ICA-cleaned EEG (extract_features_v2.py on data/derivatives/ica)
   - the 14 features are averaged over all windows of a participant; a participant recorded twice
     (sub-2174 + sub-2174A) gets the average over both recordings
   - absolute band powers (V^2) are also given as log10(uV^2), the scale used for modelling,
     because raw power is strongly skewed
   - label: FEP = 1, control = 0
   -> results/participant_level/feature_matrix.csv

2. Baseline classifier: logistic regression (standardised features, balanced class weights)
   - rows are participants, so ordinary stratified K-fold already keeps each person in one fold
   - 20 repeats of stratified 5-fold CV -> mean +/- SD of balanced accuracy, ROC-AUC,
     sensitivity, specificity
   - pooled out-of-fold probability per participant (mean over repeats) -> confusion matrix and
     bootstrap 95% CIs (participants resampled)
   - permutation test (labels shuffled across participants, same 20-repeat CV)
   - standardised coefficients from a fit on all participants (direction of each feature)

Note: "mean" (average voltage of a 1-40 Hz filtered window) is ~0 uV and reflects filter residue,
not brain activity; run once with --drop mean and report that as the defensible result.

Usage:
    python src/participant_level.py --input results/ica/features_global_w5s.csv
    python src/participant_level.py --input results/ica/features_global_w5s.csv --drop mean --out results/participant_level_no_mean
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["mean", "std", "variance", "rms",
            "delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power",
            "delta_relative", "theta_relative", "alpha_relative", "beta_relative", "gamma_relative"]
ABS = [f for f in FEATURES if f.endswith("_power")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/ica/features_global_w5s.csv")
    p.add_argument("--out", default="results/participant_level")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--drop", nargs="*", default=[],
                   help="features to leave out of the model, e.g. --drop mean")
    return p.parse_args()


def build_matrix(path):
    w = pd.read_csv(path)
    w["participant_id"] = w["subject_id"].astype(str).str.replace(r"A$", "", regex=True)
    g = w.groupby("participant_id")
    M = g[FEATURES].mean()
    M.insert(0, "n_windows", g.size())
    M.insert(0, "recordings", g["subject_id"].agg(lambda s: " ".join(sorted(s.unique()))))
    for f in ABS:                                     # V^2 -> log10(uV^2)
        M[f"log_{f}_uV2"] = np.log10(M[f] * 1e12)
    M["label_fep"] = (g["type"].first() == "Psychosis").astype(int)
    return M


def model():
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))])


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"balanced_accuracy": balanced_accuracy_score(y, pred), "roc_auc": roc_auc_score(y, prob),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp)}


def cv_probs(X, y, seed, folds):
    prob = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        m = model().fit(X[tr], y[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return prob


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = build_matrix(a.input)
    model_cols = [f for f in FEATURES if f not in ABS] + [f"log_{f}_uV2" for f in ABS]
    model_cols = [c for c in model_cols if c not in a.drop and c.replace("log_", "").replace("_uV2", "") not in a.drop]
    M.to_csv(os.path.join(a.out, "feature_matrix.csv"), index_label="participant_id")
    X, y = M[model_cols].to_numpy(float), M["label_fep"].to_numpy()
    print(f"feature matrix: {len(M)} participants x {len(model_cols)} features "
          f"(FEP = {y.sum()}, control = {(y == 0).sum()}) -> {a.out}/feature_matrix.csv")

    # --- repeated CV
    seeds = [a.seed + r for r in range(a.repeats)]
    rows, probs = [], []
    for s in seeds:
        p = cv_probs(X, y, s, a.folds)
        probs.append(p)
        rows.append({"seed": s, **metrics(y, p)})
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(a.out, "repeats.csv"), index=False)
    pooled = np.mean(probs, axis=0)
    pm = metrics(y, pooled)

    rng = np.random.default_rng(a.seed)
    boot = []
    for _ in range(a.bootstrap):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boot.append(metrics(y[i], pooled[i]))
    B = pd.DataFrame(boot)

    print(f"\nLogistic regression, {a.repeats} x {a.folds}-fold stratified CV (one row per participant)")
    print(f"{'metric':20s} {'mean ± SD over repeats':>24s} {'range':>15s} {'pooled [95% CI]':>24s}")
    for k in ("balanced_accuracy", "roc_auc", "sensitivity", "specificity"):
        lo, hi = np.percentile(B[k], [2.5, 97.5])
        print(f"{k:20s} {R[k].mean():>14.3f} ± {R[k].std():.3f} {R[k].min():>8.3f}–{R[k].max():.3f}"
              f" {pm[k]:>11.3f} [{lo:.3f}, {hi:.3f}]")
    tn, fp, fn, tp = confusion_matrix(y, (pooled >= 0.5).astype(int)).ravel()
    print(f"\npooled confusion matrix: FEP correctly found {tp}/{tp+fn}, controls correctly found {tn}/{tn+fp}"
          f" (false positives {fp}, false negatives {fn})")

    # --- permutation test (statistic = mean balanced accuracy over the same repeats)
    obs = R["balanced_accuracy"].mean()
    null = []
    for _ in range(a.permutations):
        yp = rng.permutation(y)
        null.append(np.mean([balanced_accuracy_score(yp, cv_probs(X, yp, s, a.folds) >= 0.5)
                             for s in seeds[:5]]))
    obs5 = np.mean([balanced_accuracy_score(y, probs[i] >= 0.5) for i in range(5)])
    pval = (np.sum(np.array(null) >= obs5) + 1) / (len(null) + 1)
    print(f"permutation test ({a.permutations} shuffles, 5 repeats each): observed {obs5:.3f}, "
          f"null mean {np.mean(null):.3f}, null 95th percentile {np.percentile(null, 95):.3f}, p = {pval:.3f}")

    # --- coefficients
    full = model().fit(X, y)
    coef = pd.Series(full.named_steps["clf"].coef_[0], index=model_cols).sort_values()
    print("\nstandardised coefficients (fit on all 77; + = higher in FEP, - = lower in FEP):")
    for k, v in coef.items():
        print(f"  {k:24s} {v:+.3f}")

    pd.DataFrame({"participant_id": M.index, "label_fep": y, "prob_fep_mean_over_repeats": pooled}).to_csv(
        os.path.join(a.out, "participant_probabilities.csv"), index=False)
    summary = pd.DataFrame({k: {"mean": R[k].mean(), "sd": R[k].std(), "pooled": pm[k],
                                "ci_low": np.percentile(B[k], 2.5), "ci_high": np.percentile(B[k], 97.5)}
                            for k in ("balanced_accuracy", "roc_auc", "sensitivity", "specificity")}).T
    summary["permutation_p_balanced_accuracy"] = pval
    summary.round(4).to_csv(os.path.join(a.out, "summary.csv"))
    coef.round(4).to_csv(os.path.join(a.out, "coefficients.csv"), header=["coef_std"])
    print("\nsaved:", a.out, "(feature_matrix, repeats, summary, participant_probabilities, coefficients)")


if __name__ == "__main__":
    main()
