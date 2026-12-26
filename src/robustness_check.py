"""
FEP EEG - ROBUSTNESS CHECKS FOR THE POSTERIOR BETA / NEGATIVE-SYMPTOM FINDING

Two questions a reviewer will ask:

A. Is it residual MUSCLE activity?
   People with more negative symptoms might simply have been more tense.
   -> within patients: do SANS scores relate to how many muscle components ICA removed?
   -> does the SANS-beta correlation survive controlling for muscle-component count?
   -> do patients and controls differ in muscle components?

B. Is "more relative beta" just the mirror image of "less alpha"?
   Relative power is a share of the total, so if alpha falls, beta's share rises.
   -> recompute ABSOLUTE posterior power (log10 uV^2) per band from the ICA-cleaned data
   -> test group differences (age, sex, dose adjusted) and SANS correlations on absolute beta,
      and on beta controlling for alpha.

Inputs (all from earlier steps):
  data/derivatives/ica                  cleaned recordings + ica_log.csv   (ica_clean.py)
  results/v3/features_v3_w5s.csv        relative posterior beta           (extract_features_v3.py)
  data/ds003944/participants.tsv, phenotype/medication.tsv, phenotype/sans.tsv

Usage:
    python src/robustness_check.py
(absolute power is computed once, ~5 min, and cached in results/robustness/abs_power.csv)
"""

import argparse
import os
import sys
import warnings

import mne
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features_v2 import find_subject_id, load_channel_types  # noqa: E402
from extract_features_v3 import BANDS, band_power, region_of  # noqa: E402
from group_stats import ols  # noqa: E402
from medication_check import person_id, read_pheno, symptom_scores  # noqa: E402

warnings.filterwarnings("ignore")
POSTERIOR = ("parietal", "occipital")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ica", default="data/derivatives/ica")
    p.add_argument("--data", default="data/ds003944")
    p.add_argument("--v3", default="results/v3/features_v3_w5s.csv")
    p.add_argument("--out", default="results/robustness")
    p.add_argument("--window", type=float, default=5.0)
    p.add_argument("--max-windows", type=int, default=60)
    p.add_argument("--recompute", action="store_true", help="ignore the cached abs_power.csv")
    return p.parse_args()


# --------------------------------------------------------------------------- absolute power
def absolute_power(ica_root, window, max_windows):
    vhdrs = sorted(os.path.join(r, f) for r, _, fs in os.walk(ica_root) for f in fs
                   if f.endswith("_desc-ica_eeg.vhdr"))
    rows = []
    for k, vhdr in enumerate(vhdrs, 1):
        sid = find_subject_id(vhdr)
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
        types = load_channel_types(vhdr, raw)
        eeg = [n for n in raw.ch_names if types[n] == "EEG"]
        post = [n for n in eeg if region_of(n) in POSTERIOR]
        raw.pick(eeg).filter(1.0, 40.0, verbose=False)
        sf = raw.info["sfreq"]
        data = raw.get_data(picks=post) * 1e6                     # uV
        win = int(round(window * sf))
        n_win = min(data.shape[1] // win, max_windows)
        bp = {b: [] for b in BANDS}
        for w in range(n_win):
            f, psd = welch(data[:, w * win:(w + 1) * win], fs=sf, nperseg=int(2 * sf),
                           noverlap=int(sf))
            m = (f >= 1) & (f <= 40)
            mean_psd = psd[:, m].mean(axis=0)
            for b, (lo, hi) in BANDS.items():
                bp[b].append(band_power(f[m], mean_psd, lo, hi))
        row = {"subject_id": sid, "n_channels": len(post), "n_windows": n_win}
        row.update({f"post_abs_{b}": np.log10(np.mean(v)) for b, v in bp.items()})
        rows.append(row)
        print(f"  [{k}/{len(vhdrs)}] {sid}: {len(post)} posterior channels, {n_win} windows")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- stats helpers
def partial_spearman(df, x, y, covs):
    """Rank-based partial correlation of x and y controlling for covs (list)."""
    d = df[[x, y] + covs].dropna().rank()
    Z = np.column_stack([np.ones(len(d))] + [d[c] for c in covs])
    rx = d[x] - Z @ np.linalg.lstsq(Z, d[x], rcond=None)[0]
    ry = d[y] - Z @ np.linalg.lstsq(Z, d[y], rcond=None)[0]
    r, _ = stats.pearsonr(rx, ry)
    dof = len(d) - 2 - len(covs)
    t = r * np.sqrt(dof / max(1 - r ** 2, 1e-12))
    return r, 2 * stats.t.sf(abs(t), dof), len(d)


def spear(df, x, y):
    d = df[[x, y]].dropna()
    r, p = stats.spearmanr(d[x], d[y])
    return r, p, len(d)


def line(label, r, p, n):
    flag = "  <-- p<0.05" if p < 0.05 else ""
    print(f"  {label:58s} rho={r:+.3f}  p={p:.3f}  n={n}{flag}")


def group_effect(F, col):
    G = F.dropna(subset=[col, "dose", "age", "sex_m"])
    y = (G[col] - G[col].mean()) / G[col].std()
    X = np.column_stack([np.ones(len(G)), G.fep, G.age, G.sex_m, G.dose / 100])
    b, se, p = ols(y.to_numpy(), X)
    return b[1], p[1], len(G)


# --------------------------------------------------------------------------- main
def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)

    # participants, dose, SANS
    P = pd.read_csv(os.path.join(a.data, "participants.tsv"), sep="\t")
    P["person"] = person_id(P["participant_id"])
    P = P.groupby("person").first()
    P["sex_m"] = (P["gender"].astype(str).str.upper().str[0] == "M").astype(float)
    ph = os.path.join(a.data, "phenotype")
    med = read_pheno(os.path.join(ph, "medication.tsv")).select_dtypes("number")
    P["dose"] = med.iloc[:, 0].reindex(P.index)
    P.loc[P["type"] != "Psychosis", "dose"] = P.loc[P["type"] != "Psychosis", "dose"].fillna(0)
    sans = symptom_scores(os.path.join(ph, "sans.tsv"), "sans")
    sans_col = "sans_global_sum" if "sans_global_sum" in sans else sans.columns[0]

    # ICA log (muscle / eye components per recording -> per person)
    log = pd.read_csv(os.path.join(a.ica, "ica_log.csv"))
    log["person"] = person_id(log["subject_id"])
    L = log.groupby("person")[["n_muscle_artifact", "n_eye_blink", "n_removed",
                               "pct_var_removed"]].mean()

    # relative posterior beta/alpha from v3
    v3 = pd.read_csv(a.v3)
    v3["person"] = person_id(v3["subject_id"])
    V = v3.groupby("person").mean(numeric_only=True)
    rel = pd.DataFrame(index=V.index)
    for band in ("alpha", "beta"):
        rel[f"post_rel_{band}"] = V[[f"{r}__{band}_relative" for r in POSTERIOR]].mean(axis=1)

    # absolute posterior power (cached)
    cache = os.path.join(a.out, "abs_power.csv")
    if os.path.exists(cache) and not a.recompute:
        A = pd.read_csv(cache)
        print(f"using cached absolute power: {cache}")
    else:
        print("computing absolute posterior power from the ICA-cleaned data ...")
        A = absolute_power(a.ica, a.window, a.max_windows)
        A.to_csv(cache, index=False)
    A["person"] = person_id(A["subject_id"])
    A = A.groupby("person").mean(numeric_only=True)

    F = (P[["type", "age", "sex_m", "dose"]].join(sans).join(L).join(rel)
         .join(A.filter(like="post_abs_")))
    F["fep"] = (F["type"] == "Psychosis").astype(float)
    F["post_abs_beta_minus_alpha"] = F["post_abs_beta"] - F["post_abs_alpha"]   # log ratio
    pat = F[F.fep == 1]
    F.to_csv(os.path.join(a.out, "per_person.csv"))

    # ---------------- A. muscle
    print("\n=== A. Is it residual muscle activity? ===")
    m_p = F.loc[F.fep == 1, "n_muscle_artifact"]
    m_c = F.loc[F.fep == 0, "n_muscle_artifact"]
    print(f"  muscle components removed: FEP {m_p.mean():.2f} vs control {m_c.mean():.2f} "
          f"(Mann-Whitney p={stats.mannwhitneyu(m_p.dropna(), m_c.dropna()).pvalue:.3f})")
    line(f"{sans_col} vs n_muscle_artifact (FEP)", *spear(pat, sans_col, "n_muscle_artifact"))
    line(f"{sans_col} vs pct_var_removed (FEP)", *spear(pat, sans_col, "pct_var_removed"))
    line("post_rel_beta vs n_muscle_artifact (FEP)", *spear(pat, "post_rel_beta", "n_muscle_artifact"))
    line(f"{sans_col} vs post_rel_beta  (reference)", *spear(pat, sans_col, "post_rel_beta"))
    line(f"  same, controlling for muscle components",
         *partial_spearman(pat, sans_col, "post_rel_beta", ["n_muscle_artifact"]))
    line(f"  same, controlling for muscle components + dose",
         *partial_spearman(pat, sans_col, "post_rel_beta", ["n_muscle_artifact", "dose"]))

    # ---------------- B. absolute vs relative
    print("\n=== B. Is 'more beta' just the mirror of 'less alpha'? ===")
    print("  group difference FEP - control (SD units; adjusted for age, sex, dose):")
    for col in ("post_rel_alpha", "post_rel_beta", "post_abs_alpha", "post_abs_beta",
                "post_abs_beta_minus_alpha"):
        b, p, n = group_effect(F, col)
        flag = "  <-- p<0.05" if p < 0.05 else ""
        print(f"    {col:28s} {b:+.2f} SD  p={p:.3f}  n={n}{flag}")
    print(f"  within FEP, correlation with {sans_col}:")
    line("absolute posterior beta", *spear(pat, sans_col, "post_abs_beta"))
    line("absolute posterior alpha", *spear(pat, sans_col, "post_abs_alpha"))
    line("absolute beta, controlling for absolute alpha",
         *partial_spearman(pat, sans_col, "post_abs_beta", ["post_abs_alpha"]))
    line("absolute beta, controlling for alpha + dose + muscle",
         *partial_spearman(pat, sans_col, "post_abs_beta",
                           ["post_abs_alpha", "dose", "n_muscle_artifact"]))
    line("log beta/alpha ratio", *spear(pat, sans_col, "post_abs_beta_minus_alpha"))

    print("\nHow to read this:")
    print("  A passes if SANS is NOT related to muscle components and the SANS-beta rho stays")
    print("    similar after controlling for them.")
    print("  B passes if absolute beta (or beta controlling for alpha) still relates to SANS;")
    print("    if only relative beta does, the finding is mainly about reduced alpha.")
    print("saved:", os.path.join(a.out, "per_person.csv"))


if __name__ == "__main__":
    main()
