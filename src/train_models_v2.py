"""
FEP EEG - MODEL TRAINING & EVALUATION v2  (Review 2)

* Input: a per-window feature table (features_global_*.csv or features_spatial_*.csv)
* Validation: StratifiedGroupKFold by subject -> no subject in both train and test
* Scaling (and optional PCA) fitted INSIDE each training fold (sklearn Pipeline)
* Models: Logistic Regression, SVM-RBF, Random Forest, XGBoost
  (falls back to sklearn GradientBoosting if xgboost is not installed)
* Window-level and subject-level metrics (subject = mean of window probabilities)
* Permutation test on subject-level balanced accuracy for the best model
* Feature-family ablation: --features time | freq | all

Usage:
    python src/train_models_v2.py --input results/features_global_w5s.csv --out results/ml_global
    python src/train_models_v2.py --input results/features_spatial_w5s.csv --pca 30
    python src/train_models_v2.py --input results/features_global_w5s.csv --features freq
"""

import argparse
import os
import sys
import warnings; warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, confusion_matrix,
                             roc_curve)

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

ID_COLS = {"subject_id", "type", "window", "ptp_max_uV"}
TIME_KEYS = ("mean", "std", "variance", "rms")
POSITIVE = "Psychosis"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="results/ml")
    p.add_argument("--folds", type=int, default=None, help="default: min(5, smallest class size)")
    p.add_argument("--pca", type=int, default=None, help="n PCA components fitted inside folds")
    p.add_argument("--features", choices=["all", "time", "freq"], default="all")
    p.add_argument("--ptp-reject", type=float, default=None,
                   help="drop windows whose max peak-to-peak exceeds this many microvolts")
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_models(seed):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                       class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                               random_state=seed, n_jobs=-1),
    }
    if HAVE_XGB:
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8,
                                          eval_metric="logloss", random_state=seed, n_jobs=-1)
    else:
        models["GradientBoosting(sklearn)"] = GradientBoostingClassifier(random_state=seed)
    return models


def make_pipeline(model, pca):
    steps = [("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=pca)))
    steps.append(("clf", model))
    return Pipeline(steps)


def metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


def cross_validate(pipe, X, y, groups, cv):
    """Out-of-fold window probabilities; returns window probs and subject-level table."""
    prob = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        pipe.fit(X[tr], y[tr])
        prob[te] = pipe.predict_proba(X[te])[:, 1]
    subj = (pd.DataFrame({"subject": groups, "y": y, "prob": prob})
            .groupby("subject").agg(y=("y", "first"), prob=("prob", "mean")).reset_index())
    return prob, subj


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.RandomState(a.seed)

    df = pd.read_csv(a.input)
    if a.ptp_reject is not None and "ptp_max_uV" in df:
        before = len(df)
        df = df[df["ptp_max_uV"] <= a.ptp_reject].reset_index(drop=True)
        print(f"artifact rejection: dropped {before - len(df)} of {before} windows "
              f"(ptp > {a.ptp_reject} uV)")

    feat_cols = [c for c in df.columns if c not in ID_COLS]
    if a.features == "time":
        feat_cols = [c for c in feat_cols if c.split("__")[-1] in TIME_KEYS]
    elif a.features == "freq":
        feat_cols = [c for c in feat_cols if c.split("__")[-1] not in TIME_KEYS]

    X = df[feat_cols].to_numpy(dtype=float)
    y = (df["type"] == POSITIVE).astype(int).to_numpy()
    # group by base subject ID so a re-recording like sub-2174A stays with sub-2174
    groups = df["subject_id"].astype(str).str.replace(r"A$", "", regex=True).to_numpy()
    if (groups != df["subject_id"].to_numpy()).any():
        print("note: 'A'-suffixed recordings grouped with their base subject for CV")

    n_subj = pd.Series(y, index=groups).groupby(level=0).first()
    n_pos, n_neg = int(n_subj.sum()), int((n_subj == 0).sum())
    folds = a.folds or max(2, min(5, n_pos, n_neg))
    print(f"windows={len(y)}  features={X.shape[1]}  subjects={len(n_subj)} "
          f"({POSITIVE}={n_pos}, other={n_neg})  folds={folds}  feature set={a.features}")
    if min(n_pos, n_neg) < 2:
        sys.exit("need at least 2 subjects per class for grouped CV")

    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=a.seed)
    rows, curves, best = [], {}, None

    for name, model in build_models(a.seed).items():
        pipe = make_pipeline(model, a.pca)
        prob, subj = cross_validate(pipe, X, y, groups, cv)
        w = metrics(y, (prob >= 0.5).astype(int), prob)
        s = metrics(subj["y"], (subj["prob"] >= 0.5).astype(int), subj["prob"])
        rows.append({"model": name, "level": "window", **w})
        rows.append({"model": name, "level": "subject", **s})
        curves[name] = roc_curve(subj["y"], subj["prob"])
        cm = confusion_matrix(subj["y"], (subj["prob"] >= 0.5).astype(int), labels=[0, 1])
        pd.DataFrame(cm, index=["true_other", f"true_{POSITIVE}"],
                     columns=["pred_other", f"pred_{POSITIVE}"]
                     ).to_csv(os.path.join(a.out, f"confusion_subject_{name}.csv"))
        subj.assign(model=name).to_csv(os.path.join(a.out, f"subject_predictions_{name}.csv"),
                                       index=False)
        print(f"{name:28s} window bal-acc={w['balanced_acc']:.3f} auc={w['roc_auc']:.3f} | "
              f"subject bal-acc={s['balanced_acc']:.3f} auc={s['roc_auc']:.3f}")
        if best is None or s["balanced_acc"] > best[1]:
            best = (name, s["balanced_acc"], model)

    res = pd.DataFrame(rows).round(4)
    res.to_csv(os.path.join(a.out, "model_results.csv"), index=False)
    print("\n", res.to_string(index=False))

    plt.figure(figsize=(5, 5))
    for name, (fpr, tpr, _) in curves.items():
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Subject-level ROC (grouped CV)"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "roc_subject.png"), dpi=150); plt.close()

    name, observed, model = best
    print(f"\npermutation test: {name}, observed subject bal-acc = {observed:.3f}, "
          f"{a.permutations} permutations (labels shuffled across subjects)")
    null = []
    subj_ids = n_subj.index.to_numpy()
    for _ in range(a.permutations):
        perm = dict(zip(subj_ids, rng.permutation(n_subj.to_numpy())))
        y_perm = np.array([perm[g] for g in groups])
        _, sp = cross_validate(make_pipeline(model, a.pca), X, y_perm, groups, cv)
        null.append(balanced_accuracy_score(sp["y"], (sp["prob"] >= 0.5).astype(int)))
    null = np.array(null)
    p = (np.sum(null >= observed) + 1) / (len(null) + 1)
    print(f"null mean={null.mean():.3f} sd={null.std():.3f}  p = {p:.4f}")
    pd.DataFrame({"null_balanced_acc": null}).to_csv(
        os.path.join(a.out, f"permutation_null_{name}.csv"), index=False)
    with open(os.path.join(a.out, "permutation_test.txt"), "w") as f:
        f.write(f"model={name}\nobserved_subject_balanced_acc={observed:.4f}\n"
                f"n_permutations={len(null)}\nnull_mean={null.mean():.4f}\n"
                f"null_sd={null.std():.4f}\np_value={p:.4f}\n")

    for nm, mdl in build_models(a.seed).items():
        if nm in ("RandomForest", "XGBoost", "GradientBoosting(sklearn)"):
            pipe = make_pipeline(mdl, None).fit(X, y)
            imp = pd.Series(pipe["clf"].feature_importances_, index=feat_cols
                            ).sort_values(ascending=False)
            imp.to_csv(os.path.join(a.out, f"feature_importance_{nm}.csv"))
    print("\noutputs written to", a.out)


if __name__ == "__main__":
    main()