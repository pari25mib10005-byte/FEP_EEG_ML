"""
FEP EEG - LOSO CLASSIFICATION + AGE/SEX-ADJUSTED ALPHA REGRESSION
(mentor request, 29 Nov 2026: "Run LOSO validation followed by covariate-adjusted (sex and age)
 regression for alpha. Also do a 5000 permutation test this time.")

Part 1  LOSO classifier
        Same participant-level matrix as participant_level.py (one row per PERSON, sub-2174 and
        sub-2174A merged, absolute powers as log10 uV^2, 'mean' dropped by default).
        Logistic regression (scaled inside each fold, balanced class weights), leave-one-subject-out:
        77 folds, each person predicted by a model that never saw them. LOSO has no shuffle, so the
        result is one deterministic number (no repeats needed).
        -> balanced accuracy, ROC-AUC, sensitivity, specificity, confusion matrix,
           bootstrap 95% CI (persons resampled), permutation test (labels shuffled across persons,
           the whole LOSO re-run each time; default 5000).

        Caveat to report: with a weak signal, leave-one-out is biased BELOW chance
        (removing one person shifts the training class balance against that person's class).
        The permutation null has the same bias, so the p-value is still valid; the null mean is
        printed so the reader can see where 'chance' actually sits for LOSO.

Part 2  Alpha regression, adjusted for age and sex
        For each alpha measure:  alpha_z ~ FEP + age + sex   (one row per person, OLS)
        alpha is z-scored, so the FEP coefficient is the group difference in SD units.
        Reported: coefficient, 95% CI, classic p, HC3 robust p (unequal variances),
        Freedman-Lane permutation p (5000 shuffles, valid with covariates), and the
        unadjusted difference for comparison.
        Alpha measures used:
          global_abs_alpha   log10 absolute alpha, whole head      (from --input)
          global_rel_alpha   relative alpha, whole head            (from --input)
          post_abs_alpha     log10 absolute alpha, parietal+occipital  (from --posterior, if present)
          post_rel_alpha     relative alpha, parietal+occipital        (from --posterior, if present)

Every number goes into ONE table: <out>/report.md (plus CSVs).

Usage (project root):
    python src/loso_alpha.py --input results/ica/features_global_w5s.csv
    quick check first:  python src/loso_alpha.py --input results/ica/features_global_w5s.csv --permutations 200
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from participant_level import ABS, FEATURES, build_matrix, model  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/ica/features_global_w5s.csv",
                   help="per-window features from extract_features_v2.py on the ICA-cleaned data")
    p.add_argument("--participants", default="data/ds003944/participants.tsv")
    p.add_argument("--posterior", default="results/robustness/per_person.csv",
                   help="robustness_check.py output with post_abs_alpha / post_rel_alpha (optional)")
    p.add_argument("--out", default="results/loso_alpha")
    p.add_argument("--drop", nargs="*", default=["mean"],
                   help="features left out of the classifier (default: mean = filter residue)")
    p.add_argument("--permutations", type=int, default=5000)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    return p.parse_args()


# --------------------------------------------------------------------------- part 1: LOSO
def loso_probs(X, y):
    """Leave-one-subject-out: rows are persons, so each fold holds out exactly one person."""
    prob = np.empty(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        prob[i] = model().fit(X[tr], y[tr]).predict_proba(X[i:i + 1])[0, 1]
    return prob


def clf_metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, prob),
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def _null_one(X, y, seed):
    yp = np.random.default_rng(seed).permutation(y)
    prob = loso_probs(X, yp)
    return balanced_accuracy_score(yp, prob >= 0.5), roc_auc_score(yp, prob)


# --------------------------------------------------------------------------- part 2: regression
def ols_full(y, X):
    """coef, classic SE, HC3 SE, t, dof (X includes intercept)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    dof = n - k
    se = np.sqrt(np.diag(XtX_inv) * (e @ e) / dof)
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)                   # leverages
    meat = X.T @ (X * (e ** 2 / (1 - h) ** 2)[:, None])
    se_hc3 = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))
    return beta, se, se_hc3, beta / se, dof


def freedman_lane(y, fep, Z, n_perm, rng):
    """Permutation p for the FEP coefficient with nuisance covariates Z (incl. intercept)."""
    gamma = np.linalg.lstsq(Z, y, rcond=None)[0]
    fitted, resid = Z @ gamma, y - Z @ gamma
    X = np.column_stack([Z[:, :1], fep, Z[:, 1:]])
    t_obs = ols_full(y, X)[3][1]
    t_null = np.array([ols_full(fitted + rng.permutation(resid), X)[3][1] for _ in range(n_perm)])
    return (np.sum(np.abs(t_null) >= abs(t_obs)) + 1) / (n_perm + 1)


def alpha_regression(D, col, n_perm, rng):
    d = D.dropna(subset=[col, "age", "sex_m"])
    y = d[col].to_numpy(float)
    y = (y - y.mean()) / y.std(ddof=1)
    fep = d["fep"].to_numpy(float)
    Z = np.column_stack([np.ones(len(d)), d["age"], d["sex_m"]])
    X = np.column_stack([Z[:, :1], fep, Z[:, 1:]])
    b, se, se3, t, dof = ols_full(y, X)
    b0, se0, _, t0, dof0 = ols_full(y, X[:, :2])                    # unadjusted
    return {"measure": col, "n": len(d), "n_fep": int(fep.sum()), "n_control": int((fep == 0).sum()),
            "unadjusted_sd": b0[1], "unadjusted_p": 2 * stats.t.sf(abs(t0[1]), dof0),
            "adjusted_sd": b[1], "ci_low": b[1] - stats.t.ppf(0.975, dof) * se[1],
            "ci_high": b[1] + stats.t.ppf(0.975, dof) * se[1],
            "p": 2 * stats.t.sf(abs(t[1]), dof),
            "p_hc3": 2 * stats.norm.sf(abs(b[1] / se3[1])),
            "p_permutation": freedman_lane(y, fep, Z, n_perm, rng),
            "age_coef": b[2], "age_p": 2 * stats.t.sf(abs(t[2]), dof),
            "male_coef": b[3], "male_p": 2 * stats.t.sf(abs(t[3]), dof),
            "mean_fep_raw": d.loc[d.fep == 1, col].mean(),
            "mean_control_raw": d.loc[d.fep == 0, col].mean()}


# --------------------------------------------------------------------------- main
def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t_start = time.time()

    # ---- participant-level matrix (identical to participant_level.py)
    M = build_matrix(a.input)
    cols = [f for f in FEATURES if f not in ABS] + [f"log_{f}_uV2" for f in ABS]
    cols = [c for c in cols if c not in a.drop
            and c.replace("log_", "").replace("_uV2", "") not in a.drop]
    X, y = M[cols].to_numpy(float), M["label_fep"].to_numpy()
    print(f"persons: {len(y)} (FEP {y.sum()}, control {(y == 0).sum()})  features: {len(cols)}")
    print("  " + ", ".join(cols))

    # ---- part 1: LOSO
    prob = loso_probs(X, y)
    m = clf_metrics(y, prob)
    boot = []
    for _ in range(a.bootstrap):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boot.append(clf_metrics(y[i], prob[i]))
    B = pd.DataFrame(boot)
    ci = {k: np.percentile(B[k], [2.5, 97.5]) for k in
          ("balanced_accuracy", "roc_auc", "sensitivity", "specificity")}

    print(f"\nLOSO logistic regression: bal-acc {m['balanced_accuracy']:.3f}, "
          f"AUC {m['roc_auc']:.3f}  -> running {a.permutations} permutations ...")
    t0 = time.time()
    seeds = rng.integers(0, 2 ** 31 - 1, a.permutations)
    null = np.array(Parallel(n_jobs=a.n_jobs)(delayed(_null_one)(X, y, int(s)) for s in seeds))
    p_bal = (np.sum(null[:, 0] >= m["balanced_accuracy"]) + 1) / (len(null) + 1)
    p_auc = (np.sum(null[:, 1] >= m["roc_auc"]) + 1) / (len(null) + 1)
    print(f"  done in {(time.time() - t0) / 60:.1f} min; null bal-acc mean {null[:, 0].mean():.3f}, "
          f"95th pct {np.percentile(null[:, 0], 95):.3f}; p(bal-acc) = {p_bal:.4f}, p(AUC) = {p_auc:.4f}")

    pd.DataFrame({"participant_id": M.index, "label_fep": y, "prob_fep_loso": prob}).to_csv(
        os.path.join(a.out, "loso_predictions.csv"), index=False)
    pd.DataFrame(null, columns=["null_balanced_accuracy", "null_roc_auc"]).to_csv(
        os.path.join(a.out, "loso_permutation_null.csv"), index=False)

    # ---- part 2: alpha regression
    P = pd.read_csv(a.participants, sep="\t")
    P["person"] = P["participant_id"].astype(str).str.replace(r"A$", "", regex=True)
    P = P.groupby("person").first()
    sexcol = next((c for c in ("gender", "sex", "Gender", "Sex") if c in P.columns), None)
    if sexcol is None or "age" not in P.columns:
        sys.exit(f"participants.tsv needs age and gender/sex columns; has {list(P.columns)}")
    P["sex_m"] = (P[sexcol].astype(str).str.upper().str[0] == "M").astype(float)

    D = pd.DataFrame({"global_abs_alpha": M["log_alpha_power_uV2"],
                      "global_rel_alpha": M["alpha_relative"],
                      "fep": M["label_fep"].astype(float)}, index=M.index)
    measures = ["global_abs_alpha", "global_rel_alpha"]
    if a.posterior and os.path.exists(a.posterior):
        post = pd.read_csv(a.posterior, index_col=0)
        for c in ("post_abs_alpha", "post_rel_alpha"):
            if c in post:
                D[c] = post[c].reindex(D.index)
                measures.append(c)
    else:
        print(f"\nnote: {a.posterior} not found -> posterior alpha skipped "
              "(run robustness_check.py first to include it)")
    D = D.join(P[["age", "sex_m"]], how="left")

    print(f"\nalpha ~ FEP + age + sex  ({a.permutations} Freedman-Lane permutations each)")
    R = pd.DataFrame([alpha_regression(D, c, a.permutations, rng) for c in measures])
    R.to_csv(os.path.join(a.out, "alpha_regression.csv"), index=False, float_format="%.5g")
    print(R[["measure", "n", "adjusted_sd", "ci_low", "ci_high", "p", "p_hc3", "p_permutation"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- one table with everything
    def f3(v): return f"{v:.3f}"
    lines = [
        "# LOSO classification and age/sex-adjusted alpha regression", "",
        f"Input: `{a.input}` · {len(y)} persons (FEP {y.sum()}, control {(y == 0).sum()}) · "
        f"{len(cols)} features ({', '.join(cols)})", "",
        "## 1. Leave-one-subject-out logistic regression", "",
        "| Metric | Value | 95% CI (bootstrap, persons) |", "|---|---|---|"]
    for k, lab in (("balanced_accuracy", "Balanced accuracy"), ("roc_auc", "ROC-AUC"),
                   ("sensitivity", "Sensitivity (FEP found)"),
                   ("specificity", "Specificity (controls found)")):
        lines.append(f"| {lab} | {f3(m[k])} | {f3(ci[k][0])} – {f3(ci[k][1])} |")
    lines += [
        f"| Confusion | FEP correct {m['tp']}/{m['tp'] + m['fn']}, controls correct "
        f"{m['tn']}/{m['tn'] + m['fp']} | |",
        f"| Permutation p, balanced accuracy ({len(null)} shuffles) | {p_bal:.4f} | |",
        f"| Permutation p, ROC-AUC | {p_auc:.4f} | |",
        f"| Null balanced accuracy: mean / 95th percentile | {f3(null[:, 0].mean())} / "
        f"{f3(np.percentile(null[:, 0], 95))} | |", "",
        (f"Under shuffled labels LOSO averages {f3(null[:, 0].mean())}, not 0.500 "
         "(leave-one-out bias); the permutation p already accounts for this."
         if null[:, 0].mean() < 0.49 else
         "The null is centred near 0.5, so leave-one-out bias is negligible here."), "",
        "## 2. Alpha ~ FEP + age + sex (one row per person, alpha z-scored)", "",
        "| Alpha measure | n (FEP/ctrl) | Unadjusted (SD) | Adjusted FEP − control (SD) | 95% CI "
        "| p | p (HC3) | p (permutation) | age p | sex p |",
        "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        lines.append(
            f"| {r.measure} | {r.n} ({r.n_fep}/{r.n_control}) | {r.unadjusted_sd:+.2f} "
            f"(p {r.unadjusted_p:.3f}) | {r.adjusted_sd:+.2f} | {r.ci_low:+.2f} to {r.ci_high:+.2f} "
            f"| {r.p:.4f} | {r.p_hc3:.4f} | {r.p_permutation:.4f} | {r.age_p:.3f} | {r.male_p:.3f} |")
    lines += ["", "Negative = lower alpha in FEP. Permutation = Freedman–Lane "
              f"({a.permutations} shuffles), valid with covariates.",
              f"\nRun time {(time.time() - t_start) / 60:.1f} min."]
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    pd.DataFrame([{**{k: m[k] for k in ci}, **{f"{k}_ci_low": ci[k][0] for k in ci},
                   **{f"{k}_ci_high": ci[k][1] for k in ci}, "p_perm_bal_acc": p_bal,
                   "p_perm_auc": p_auc, "null_bal_acc_mean": null[:, 0].mean(),
                   "n_permutations": len(null)}]).round(4).to_csv(
        os.path.join(a.out, "loso_summary.csv"), index=False)
    print(f"\nall results in one table: {os.path.join(a.out, 'report.md')}")


if __name__ == "__main__":
    main()
