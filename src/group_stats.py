"""
FEP EEG - GROUP STATISTICS WITH COVARIATES

For every feature in a per-window feature CSV:
  1. average windows -> one value per PERSON (sub-2174 + sub-2174A merged)
  2. linear regression   feature_z ~ psychosis + age + sex
     (feature z-scored, so the psychosis coefficient is a difference in SD units)
  3. multiple-comparison correction across all features: Bonferroni and
     Benjamini-Hochberg FDR
Absolute band powers ("*_power" from v2) are log10-transformed first.

Also prints whether the groups differ in age and sex.

Usage:
    python src/group_stats.py --input results/ica/features_global_w5s.csv
    python src/group_stats.py --input results/v3/features_v3_w5s.csv --out results/v3/group_stats.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_v2 import ID_COLS, POSITIVE  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--participants", default="data/ds003944/participants.tsv")
    p.add_argument("--out", default=None, help="CSV (default: next to input)")
    p.add_argument("--covariates", nargs="*", default=["age", "sex"],
                   help="any of: age sex (empty = unadjusted)")
    return p.parse_args()


def ols(y, X):
    """coef, SE, p for each column of X (X already has an intercept)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    t = beta / se
    return beta, se, 2 * stats.t.sf(np.abs(t), dof)


def bh_fdr(p):
    p = np.asarray(p)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def main():
    a = parse_args()
    P = pd.read_csv(a.participants, sep="\t")
    P["person"] = P["participant_id"].astype(str).str.replace(r"A$", "", regex=True)
    P = P.groupby("person").first()
    P["sex_m"] = (P["gender"].astype(str).str.upper().str[0] == "M").astype(float)

    df = pd.read_csv(a.input)
    # "mean" of a high-pass-filtered signal is ~0 noise, not a brain measure
    feats = [c for c in df.columns if c not in ID_COLS and c.split("__")[-1] != "mean"]
    df["person"] = df["subject_id"].astype(str).str.replace(r"A$", "", regex=True)
    F = df.groupby("person")[feats].mean()
    F = F.join(P[["type", "age", "sex_m"]], how="inner")
    F["fep"] = (F["type"] == POSITIVE).astype(float)

    g1, g0 = F[F.fep == 1], F[F.fep == 0]
    print(f"persons: {len(F)} ({POSITIVE}={len(g1)}, Control={len(g0)})")
    print(f"age: {g1.age.mean():.1f} ± {g1.age.std():.1f} vs {g0.age.mean():.1f} ± "
          f"{g0.age.std():.1f}  (Mann-Whitney p={stats.mannwhitneyu(g1.age, g0.age).pvalue:.3f})")
    ct = pd.crosstab(F.fep, F.sex_m)
    print(f"male: {int(g1.sex_m.sum())}/{len(g1)} vs {int(g0.sex_m.sum())}/{len(g0)}  "
          f"(chi2 p={stats.chi2_contingency(ct)[1]:.3f})")

    cov = [c for c in a.covariates if c in ("age", "sex")]
    rows = []
    for c in feats:
        y = F[c].to_numpy(float)
        if c.endswith("_power"):
            y = np.log10(np.maximum(y, 1e-30))
        if np.nanstd(y) == 0:
            continue
        y = (y - y.mean()) / y.std()
        cols = [np.ones(len(F)), F["fep"].to_numpy()]
        cols += [F["age"].to_numpy()] if "age" in cov else []
        cols += [F["sex_m"].to_numpy()] if "sex" in cov else []
        beta, se, p = ols(y, np.column_stack(cols))
        row = {"feature": c, "fep_minus_control_sd": beta[1], "ci_low": beta[1] - 1.96 * se[1],
               "ci_high": beta[1] + 1.96 * se[1], "p": p[1],
               "mean_psychosis": F.loc[F.fep == 1, c].mean(),
               "mean_control": F.loc[F.fep == 0, c].mean()}
        if "age" in cov:
            row["age_p"] = p[2]
        rows.append(row)

    R = pd.DataFrame(rows)
    R["p_fdr"] = bh_fdr(R["p"])
    R["p_bonferroni"] = np.minimum(R["p"] * len(R), 1)
    R = R.sort_values("p")
    out = a.out or os.path.join(os.path.dirname(a.input) or ".", "group_stats.csv")
    R.to_csv(out, index=False, float_format="%.5g")

    adj = "+".join(cov) if cov else "none"
    print(f"\n{len(R)} features, adjusted for: {adj}.  Top 15 by p:")
    show = R.head(15)[["feature", "fep_minus_control_sd", "ci_low", "ci_high", "p", "p_fdr"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nsignificant after FDR (q<0.05): {int((R.p_fdr < 0.05).sum())}   "
          f"after Bonferroni: {int((R.p_bonferroni < 0.05).sum())}")
    print("saved:", out)


if __name__ == "__main__":
    main()
