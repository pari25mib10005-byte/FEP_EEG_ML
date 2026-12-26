"""
FEP EEG - DATA-LEAKAGE DEMO  (window-level vs person-level cross-validation)

Same features, same models, same pipeline (scaling inside folds) as
train_models_v2.py. Only the way windows are split into train/test changes:

  window_split     StratifiedKFold over windows. Windows of the SAME person end up in
                   both train and test -> the model can recognise the person instead
                   of the diagnosis (LEAKY).
  recording_split  StratifiedGroupKFold grouped by recording ID. sub-2174 and sub-2174A
                   are the same person recorded twice, so they can still be split across
                   train and test (PARTLY LEAKY).
  person_split     StratifiedGroupKFold grouped by person (A suffix removed), the
                   setup used in train_models_v2.py (CORRECT).

Each scheme is repeated over several CV seeds and reported at window and person level.

Extra "fingerprint" test: predict WHO a window belongs to (77-class problem) with a
window-level split. If accuracy is far above chance (1/77), every window carries a
person-specific signature, which is exactly what the leaky split exploits.

Usage:
    python src/leakage_demo.py --input results/features_global_w5s_avgref.csv --out results/leakage
    python src/leakage_demo.py --input results/ica/features_global_w5s.csv --out results/leakage_ica
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_models_v2 import ID_COLS, POSITIVE, build_models, make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")
SCHEMES = ("window_split", "recording_split", "person_split")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="features_global_*.csv or features_spatial_*.csv")
    p.add_argument("--out", default="results/leakage")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5, help="CV seeds per scheme")
    p.add_argument("--pca", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-fingerprint", action="store_true", help="skip the person-ID test")
    return p.parse_args()


def splitter(scheme, folds, seed):
    if scheme == "window_split":
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)


def oof_probs(pipe, X, y, groups, cv):
    prob = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        pipe.fit(X[tr], y[tr])
        prob[te] = pipe.predict_proba(X[te])[:, 1]
    return prob


def score(y, prob, person):
    s = (pd.DataFrame({"p": person, "y": y, "prob": prob})
         .groupby("p").agg(y=("y", "first"), prob=("prob", "mean")))
    return {"window_bal_acc": balanced_accuracy_score(y, prob >= 0.5),
            "window_auc": roc_auc_score(y, prob),
            "person_bal_acc": balanced_accuracy_score(s["y"], s["prob"] >= 0.5),
            "person_auc": roc_auc_score(s["y"], s["prob"])}


def fingerprint(X, person, folds, seed):
    """How well can a window be traced back to its owner? (window-level split)"""
    codes, uniq = pd.factorize(person)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", RandomForestClassifier(n_estimators=300, random_state=seed,
                                                    n_jobs=-1))])
    pred = np.zeros(len(codes), dtype=int)
    for tr, te in cv.split(X, codes):
        pipe.fit(X[tr], codes[tr])
        pred[te] = pipe.predict(X[te])
    return float((pred == codes).mean()), 1.0 / len(uniq), len(uniq)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.input)
    feats = [c for c in df.columns if c not in ID_COLS]
    X = df[feats].to_numpy(float)
    y = (df["type"] == POSITIVE).astype(int).to_numpy()
    recording = df["subject_id"].astype(str).to_numpy()
    person = pd.Series(recording).str.replace(r"A$", "", regex=True).to_numpy()
    groups = {"window_split": person,       # ignored by StratifiedKFold; used for scoring
              "recording_split": recording,
              "person_split": person}
    print(f"windows={len(y)}  features={X.shape[1]}  recordings={len(set(recording))}  "
          f"persons={len(set(person))}  folds={a.folds}  repeats={a.repeats}")

    rows = []
    for name in build_models(a.seed):
        for scheme in SCHEMES:
            for r in range(a.repeats):
                seed = a.seed + r
                model = build_models(seed)[name]
                prob = oof_probs(make_pipeline(model, a.pca), X, y, groups[scheme],
                                 splitter(scheme, a.folds, seed))
                rows.append({"model": name, "scheme": scheme, "repeat": r,
                             **score(y, prob, person)})
            m = pd.DataFrame(rows).query("model == @name and scheme == @scheme")
            print(f"{name:26s} {scheme:16s} window bal-acc {m.window_bal_acc.mean():.3f}"
                  f" | person bal-acc {m.person_bal_acc.mean():.3f}"
                  f"  auc {m.person_auc.mean():.3f}")

    res = pd.DataFrame(rows)
    res.round(4).to_csv(os.path.join(a.out, "leakage_runs.csv"), index=False)
    summ = (res.groupby(["model", "scheme"])
            .agg(["mean", "std"]).drop(columns="repeat").round(3))
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()
    summ["scheme"] = pd.Categorical(summ["scheme"], SCHEMES)
    summ = summ.sort_values(["model", "scheme"])
    summ.to_csv(os.path.join(a.out, "leakage_summary.csv"), index=False)
    print("\n", summ[["model", "scheme", "window_bal_acc_mean", "window_bal_acc_std",
                      "person_bal_acc_mean", "person_auc_mean"]].to_string(index=False))

    # ---- figure: window-level balanced accuracy per model, per scheme
    models = list(dict.fromkeys(summ["model"]))
    colors = {"window_split": "#c0504d", "recording_split": "#e8a33d", "person_split": "#4f81bd"}
    labels = {"window_split": "Window split (leaky)",
              "recording_split": "Recording split (partly leaky)",
              "person_split": "Person split (correct)"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.26
    x = np.arange(len(models))
    for i, sc in enumerate(SCHEMES):
        s = summ[summ["scheme"] == sc].set_index("model").loc[models]
        ax.bar(x + (i - 1) * w, s["window_bal_acc_mean"], w, yerr=s["window_bal_acc_std"],
               color=colors[sc], label=labels[sc], capsize=3)
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.text(len(models) - 0.5, 0.505, "chance", ha="right", va="bottom", fontsize=8)
    ax.set_xticks(x, models, fontsize=9)
    ax.set_ylabel("Balanced accuracy (window level)")
    ax.set_ylim(0.4, 1.0)
    ax.set_title(f"Same data, same models: only the CV split differs "
                 f"(mean ± SD over {a.repeats} CV seeds)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "leakage_comparison.png"), dpi=160)
    plt.close(fig)

    if not a.no_fingerprint:
        acc, chance, n = fingerprint(X, person, a.folds, a.seed)
        msg = (f"person-ID fingerprint test (window split, RandomForest): accuracy {acc:.3f} "
               f"vs chance {chance:.3f} ({n} persons) -> {acc / chance:.0f}x chance")
        print("\n" + msg)
        with open(os.path.join(a.out, "fingerprint.txt"), "w") as f:
            f.write(msg + "\n")
    print("\noutputs written to", a.out)


if __name__ == "__main__":
    main()
