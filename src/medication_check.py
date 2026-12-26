"""
FEP EEG - MEDICATION AND SYMPTOM CHECK

Question: is the posterior alpha decrease / beta increase in FEP explained by
antipsychotic medication, and does it relate to symptom severity?

Uses data/ds003944/phenotype/:
  medication.tsv   antipsychotic dose per recording (0 = unmedicated, n/a = none / missing)
  bprs.tsv        symptom ratings, sum of items
  sans.tsv, saps.tsv  Andreasen scales: the global ratings (SANS Q8/13/17/22/25,
                  SAPS Q7/20/25/34) are summed separately from the items so nothing is
                  counted twice; each domain's global rating is also tested on its own

Features (from extract_features_v3.py, ICA-cleaned data), averaged per person:
  posterior_alpha = mean of parietal + occipital relative alpha
  posterior_beta  = mean of parietal + occipital relative beta
  (plus every single feature listed in --extra)

Analyses
  1. three groups: controls / unmedicated FEP (dose 0) / medicated FEP (dose > 0)
  2. regression: feature ~ FEP + dose + age + sex   (controls dose = 0)
     -> FEP coefficient = difference not explained by medication dose
  3. within patients: Spearman correlation of features with dose and symptom totals

Usage:
    python src/medication_check.py --features results/v3/features_v3_w5s.csv
"""

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from group_stats import bh_fdr, ols  # noqa: E402

POSTERIOR = ("parietal", "occipital")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="results/v3/features_v3_w5s.csv")
    p.add_argument("--data", default="data/ds003944")
    p.add_argument("--extra", nargs="*", default=["occipital__beta_relative",
                                                  "parietal__beta_relative",
                                                  "parietal__alpha_relative",
                                                  "occipital__alpha_relative"])
    p.add_argument("--out", default="results/medication_check")
    return p.parse_args()


def person_id(s):
    return s.astype(str).str.replace(r"A$", "", regex=True)


def read_pheno(path):
    """Read a phenotype tsv -> DataFrame indexed by person; print what is in it."""
    d = pd.read_csv(path, sep="\t", na_values=["n/a", "NA", "na", ""])
    idcol = d.columns[0]
    d["person"] = person_id(d[idcol])
    d = d.groupby("person").first()
    return d.drop(columns=[idcol], errors="ignore")


def describe_json(path):
    if os.path.exists(path):
        try:
            j = json.load(open(path, encoding="utf-8"))
            for k, v in j.items():
                desc = v.get("Description", v) if isinstance(v, dict) else v
                print(f"    {k}: {str(desc)[:110]}")
        except Exception as e:
            print("    (could not read json:", e, ")")


# Andreasen SANS / SAPS: item numbers of the global ratings (one per domain)
SANS_GLOBALS = {"affective_flattening": 8, "alogia": 13, "avolition_apathy": 17,
                "anhedonia_asociality": 22, "attention": 25}
SAPS_GLOBALS = {"hallucinations": 7, "delusions": 20, "bizarre_behavior": 25,
                "formal_thought_disorder": 34}


def item_number(col):
    m = re.search(r"(\d+)$", str(col))
    return int(m.group(1)) if m else None


def symptom_scores(path, name):
    """Totals per instrument. SANS/SAPS: sum of global ratings (standard composite),
    sum of items WITHOUT globals, and one score per domain. Others: sum of items."""
    d = read_pheno(path).select_dtypes("number")
    out = pd.DataFrame(index=d.index)
    globals_ = {"sans": SANS_GLOBALS, "saps": SAPS_GLOBALS}.get(name)
    nums = {c: item_number(c) for c in d.columns}
    if globals_ and all(n is not None for n in nums.values()):
        gcols = {dom: next((c for c, n in nums.items() if n == q), None)
                 for dom, q in globals_.items()}
        gcols = {k: v for k, v in gcols.items() if v is not None}
        items = [c for c in d.columns if c not in gcols.values()]
        out[f"{name}_global_sum"] = d[list(gcols.values())].sum(axis=1, min_count=len(gcols))
        out[f"{name}_items_sum"] = d[items].sum(axis=1, min_count=int(0.8 * len(items)))
        for dom, c in gcols.items():
            out[f"{name}_{dom}"] = d[c]
        print(f"  {name}: globals {list(gcols.values())} -> {name}_global_sum; "
              f"{len(items)} items -> {name}_items_sum; + {len(gcols)} domain scores")
    else:
        tot = [c for c in d.columns if "total" in c.lower()]
        out[f"{name}_total"] = (d[tot[0]] if tot else
                                d.sum(axis=1, min_count=int(0.8 * d.shape[1])))
        print(f"  {name}: {'column ' + tot[0] if tot else f'sum of {d.shape[1]} items'}")
    return out


def partial_spearman(x, y, z):
    """Spearman correlation of x and y controlling for z (rank-based partial r)."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    def resid(a):
        X = np.column_stack([np.ones(len(rz)), rz])
        return a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    r, _ = stats.pearsonr(resid(rx), resid(ry))
    n = len(x)
    t = r * np.sqrt((n - 3) / max(1 - r ** 2, 1e-12))
    return r, 2 * stats.t.sf(abs(t), n - 3)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    ph = os.path.join(a.data, "phenotype")

    # ---- participants + features
    P = pd.read_csv(os.path.join(a.data, "participants.tsv"), sep="\t")
    P["person"] = person_id(P["participant_id"])
    P = P.groupby("person").first()
    P["sex_m"] = (P["gender"].astype(str).str.upper().str[0] == "M").astype(float)
    df = pd.read_csv(a.features)
    df["person"] = person_id(df["subject_id"])
    F = df.groupby("person").mean(numeric_only=True)
    for band in ("alpha", "beta"):
        cols = [f"{r}__{band}_relative" for r in POSTERIOR if f"{r}__{band}_relative" in F]
        F[f"posterior_{band}"] = F[cols].mean(axis=1)
    feats = ["posterior_alpha", "posterior_beta"] + [c for c in a.extra if c in F]
    F = F[feats].join(P[["type", "age", "sex_m"]], how="inner")
    F["fep"] = (F["type"] == "Psychosis").astype(float)

    # ---- medication
    print("medication.json:")
    describe_json(os.path.join(ph, "medication.json"))
    med = read_pheno(os.path.join(ph, "medication.tsv")).select_dtypes("number")
    if med.shape[1] == 0:
        sys.exit("no numeric column in medication.tsv")
    dose_col = med.columns[0]
    print(f"using dose column: {dose_col!r}")
    F["dose"] = med[dose_col].reindex(F.index)
    F.loc[F.fep == 0, "dose"] = F.loc[F.fep == 0, "dose"].fillna(0)
    pat = F[F.fep == 1]
    print(f"\npatients: {len(pat)} | dose missing {pat.dose.isna().sum()} | "
          f"unmedicated (0) {(pat.dose == 0).sum()} | medicated (>0) {(pat.dose > 0).sum()}"
          f" | dose median {pat.dose[pat.dose > 0].median():.0f}")
    ctrl_dose = F.loc[F.fep == 0, "dose"]
    if (ctrl_dose > 0).any():
        print(f"WARNING: {(ctrl_dose > 0).sum()} controls have a dose > 0")

    F["group"] = np.where(F.fep == 0, "control",
                          np.where(F.dose > 0, "FEP_medicated",
                                   np.where(F.dose == 0, "FEP_unmedicated", "FEP_unknown")))

    # ---- 1. three-group table
    print("\n=== 1. mean (SD) by group ===")
    tab = F.groupby("group")[feats].agg(["mean", "std", "count"]).round(3)
    print(tab.T.to_string())
    rows = []
    for c in feats:
        ctl = F.loc[F.group == "control", c]
        for g in ("FEP_unmedicated", "FEP_medicated"):
            x = F.loc[F.group == g, c]
            if len(x) >= 3:
                d = (x.mean() - ctl.mean()) / np.sqrt((x.var() + ctl.var()) / 2)
                rows.append({"feature": c, "comparison": f"{g} vs control", "n": len(x),
                             "cohen_d": d, "p_mannwhitney": stats.mannwhitneyu(x, ctl).pvalue})
        u, m = F.loc[F.group == "FEP_unmedicated", c], F.loc[F.group == "FEP_medicated", c]
        if len(u) >= 3 and len(m) >= 3:
            d = (m.mean() - u.mean()) / np.sqrt((m.var() + u.var()) / 2)
            rows.append({"feature": c, "comparison": "medicated vs unmedicated FEP",
                         "n": f"{len(m)}/{len(u)}", "cohen_d": d,
                         "p_mannwhitney": stats.mannwhitneyu(m, u).pvalue})
    T1 = pd.DataFrame(rows)
    print("\n", T1.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- 2. regression with dose
    print("\n=== 2. feature_z ~ FEP + dose + age + sex  (controls dose = 0) ===")
    G = F.dropna(subset=["dose"])
    rows = []
    for c in feats:
        y = G[c].to_numpy(float)
        y = (y - y.mean()) / y.std()
        X = np.column_stack([np.ones(len(G)), G.fep, G.dose / 100.0, G.age, G.sex_m])
        b, se, p = ols(y, X)
        X0 = np.column_stack([np.ones(len(G)), G.fep, G.age, G.sex_m])
        b0, _, p0 = ols(y, X0)
        rows.append({"feature": c, "n": len(G),
                     "FEP_sd_without_dose": b0[1], "p_without_dose": p0[1],
                     "FEP_sd_with_dose": b[1], "p_with_dose": p[1],
                     "dose_sd_per_100mg": b[2], "p_dose": p[2]})
    T2 = pd.DataFrame(rows)
    print(T2.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- 3. correlations within patients
    print("\n=== 3. within FEP: Spearman correlation with dose and symptoms ===")
    S = pd.DataFrame(index=F.index)
    for name in ("bprs", "saps", "sans"):
        path = os.path.join(ph, f"{name}.tsv")
        if os.path.exists(path):
            S = S.join(symptom_scores(path, name))
    pat = F[F.fep == 1].join(S)
    rows = []
    for v in ["dose"] + list(S.columns):
        for c in feats:
            ok = pat[[v, c]].dropna()
            if len(ok) >= 8:
                r, p = stats.spearmanr(ok[v], ok[c])
                row = {"variable": v, "feature": c, "n": len(ok), "rho": r, "p": p}
                if v != "dose":
                    okd = pat[[v, c, "dose"]].dropna()
                    if len(okd) >= 8:
                        row["rho_partial_dose"], row["p_partial_dose"] = partial_spearman(
                            okd[v].to_numpy(), okd[c].to_numpy(), okd["dose"].to_numpy())
                rows.append(row)
    T3 = pd.DataFrame(rows)
    if len(T3):
        T3["p_fdr"] = bh_fdr(T3["p"].to_numpy())
        show = T3[T3.feature.isin(["posterior_alpha", "posterior_beta"])]
        print("(posterior_alpha / posterior_beta only; all features in correlations.csv)")
        print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if "posterior_beta" in pat and len(S.columns):
        print("\nsymptom scores vs dose (within FEP), to see if they are linked:")
        for v in S.columns:
            ok = pat[[v, "dose"]].dropna()
            if len(ok) >= 8:
                r, p = stats.spearmanr(ok[v], ok["dose"])
                print(f"  {v:34s} rho={r:+.3f} p={p:.3f}")

    T1.to_csv(os.path.join(a.out, "groups.csv"), index=False)
    T2.to_csv(os.path.join(a.out, "regression_with_dose.csv"), index=False)
    T3.to_csv(os.path.join(a.out, "correlations.csv"), index=False)
    F.join(S).to_csv(os.path.join(a.out, "per_person.csv"))
    print("\nsaved to", a.out)


if __name__ == "__main__":
    main()
