# EEG Signal Analysis and Machine Learning Classification for First Episode Psychosis

Resting-state EEG analysis of first-episode psychosis (FEP) versus healthy controls, using the public OpenNeuro dataset **ds003944**. The project asks two separate questions:

1. **Group level:** do people with FEP differ from controls in resting EEG band power?
2. **Individual level:** can resting EEG band power classify a single person as FEP or control, when validation keeps every person's data out of the training set?

The short answer: **yes at the group level, not yet at the individual level.** The project also shows how much leaky cross-validation inflates accuracy on this kind of data.

## Key results

All numbers below are read from the files in [`results/`](results/).

### 1. Group difference: reduced posterior alpha in FEP

One row per person, alpha z-scored, linear regression `alpha ~ FEP + age + sex` with HC3 robust SEs and Freedman–Lane permutation tests (5,000 shuffles). Source: [`results/loso_alpha/alpha_regression.csv`](results/loso_alpha/alpha_regression.csv).

| Alpha measure | FEP − control (SD) | 95% CI | p | p (permutation) |
|---|---|---|---|---|
| Posterior absolute alpha | −0.56 | −1.00 to −0.12 | 0.014 | 0.014 |
| Posterior relative alpha | −0.55 | −1.01 to −0.09 | 0.019 | 0.022 |
| Global absolute alpha | −0.50 | −0.95 to −0.06 | 0.027 | 0.024 |
| Global relative alpha | −0.50 | −0.96 to −0.04 | 0.035 | 0.034 |

n = 77 (47 FEP, 30 controls). Posterior = parietal + occipital channels.

**Medication.** Adding the dataset's antipsychotic-dose variable as a covariate (`alpha ~ FEP + age + sex + dose`, n = 75) leaves the effect in place: posterior absolute alpha −0.82 SD (p = 0.002) and posterior relative alpha −0.69 SD (p = 0.013), with no dose effect (p = 0.50). Sources: `src/robustness_check.py` (absolute) and [`results/medication_check/regression_with_dose.csv`](results/medication_check/regression_with_dose.csv) (relative). The dataset holds one dose variable, so the analysis can only rule out a linear dose effect, not every effect of treatment.

**Symptoms.** Within patients (n = 45), negative-symptom severity (SANS global sum) correlates with posterior **relative beta** (Spearman ρ = 0.52, p < 0.001, FDR p = 0.005), not with posterior alpha (ρ = −0.08, p = 0.58). Absolute posterior beta shows no correlation (ρ = −0.04), so this finding is about the balance of power across bands, not more beta activity. Source: [`results/medication_check/correlations.csv`](results/medication_check/correlations.csv).

### 2. Individual classification: not above chance

Leave-one-subject-out (LOSO) logistic regression on 13 person-level band-power features (77 folds, scaling inside each fold, balanced class weights). Source: [`results/loso_alpha/loso_summary.csv`](results/loso_alpha/loso_summary.csv).

| Metric | Value | 95% CI (bootstrap over persons) |
|---|---|---|
| Balanced accuracy | **0.592** | 0.479 – 0.700 |
| ROC-AUC | 0.609 | 0.482 – 0.730 |
| Sensitivity | 0.617 | 0.476 – 0.750 |
| Specificity | 0.567 | 0.393 – 0.733 |
| Permutation p (5,000 label shuffles) | 0.102 | |

### 3. Leakage demonstration: same data, different split

Window-level features, four models, five CV seeds per scheme. Only the train/test split changes. Source: [`results/leakage/leakage_summary.csv`](results/leakage/leakage_summary.csv).

| Model | Window split (leaky) | Person split (correct) |
|---|---|---|
| Random Forest | 0.80 | 0.56 |
| XGBoost | 0.79 | 0.56 |
| SVM (RBF) | 0.72 | 0.55 |
| Logistic Regression | 0.64 | 0.57 |

Window-level balanced accuracy. A person-identification test on the same features reaches 64% accuracy across 77 people (49× chance), so each window carries a personal fingerprint that a leaky split can exploit. Source: [`results/leakage/fingerprint.txt`](results/leakage/fingerprint.txt).

![Leakage comparison](docs/figures/leakage_comparison.png)

> **Note:** the 0.56–0.57 values come from the leakage demonstration (grouped 5-fold CV on window-level features). The headline individual-level result is the 0.592 LOSO balanced accuracy in section 2. They are separate analyses.

## Interpretation

Reduced posterior alpha is a reproducible group-level difference in FEP, and it remains after adjusting for age, sex and the available dose variable. Resting EEG band power on its own does not separate individuals reliably in this sample. Subject-level validation should be standard in EEG classification studies, because splitting windows from the same person across train and test sets can raise accuracy by more than 20 percentage points.

This is exploratory biomarker research. It is not a diagnostic tool and should not be used for clinical decisions.

## Data

The EEG data is **not included** in this repository. Download it from OpenNeuro:

- **Dataset:** EEG: First Episode Psychosis vs. Control Resting Task 1 (ds003944, v1.0.0)
- **Authors:** Dean Salisbury, Dylan Seebold, Brian Coffman
- **DOI:** [10.18112/openneuro.ds003944.v1.0.0](https://doi.org/10.18112/openneuro.ds003944.v1.0.0)
- **Licence:** CC0
- **Link:** https://openneuro.org/datasets/ds003944

The dataset has 82 recordings from 77 people (47 FEP, 30 controls). Five people were recorded twice (`sub-XXXX` and `sub-XXXXA`). Every analysis here merges repeat recordings per person and splits by person, so no one appears in both training and test data.

Place the dataset at `data/ds003944/`, for example with the AWS CLI (no account needed):

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds003944 data/ds003944
```

## Setup

Python 3.13 was used.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run every command from the repository root, in this order. Later steps read earlier outputs.

```bash
# 1. ICA artefact cleaning (ICLabel + VEOG/ECG cross-check) -> data/derivatives/ica
python src/ica_clean.py --data data/ds003944 --out data/derivatives/ica

# 2. Band-power features per 5 s window
python src/extract_features_v2.py --data data/derivatives/ica --out results/ica --window 5 --max-windows 60
python src/extract_features_v2.py --data data/ds003944 --out results --window 5 --max-windows 60 --reref average   # uncleaned baseline, used by the leakage demo

# 3. Regional features (frontal / central / parietal / occipital ...)
python src/extract_features_v3.py --data data/derivatives/ica --out results/v3 --window 5 --max-windows 60

# 4. Group statistics, medication and symptom checks
python src/group_stats.py --input results/v3/features_v3_w5s.csv --out results/v3/group_stats.csv
python src/medication_check.py --features results/v3/features_v3_w5s.csv
python src/robustness_check.py          # absolute posterior power; also needed by step 5

# 5. LOSO classification + age/sex-adjusted alpha regression (5,000 permutations, ~15 min)
python src/loso_alpha.py --input results/ica/features_global_w5s.csv

# 6. Leakage demonstration
python src/leakage_demo.py --input results/features_global_w5s_avgref.csv --out results/leakage
```

Optional checks:

```bash
python src/participant_level.py --input results/ica/features_global_w5s.csv --drop mean --out results/participant_level_no_mean   # repeated 5-fold CV, one row per person
python src/repeated_cv.py --inputs results/features_global_w5s_avgref.csv results/ica/features_global_w5s.csv --names baseline ica --out results/repeated_cv
python src/artifact_check.py --data data/ds003944 --ica data/derivatives/ica   # how much signal ICA removed
python src/train_models_v2.py --input results/ica/features_global_w5s.csv --out results/ml_ica   # four-model comparison, person-grouped CV
```

Each script explains its method and options in the docstring at the top of the file.

## Repository layout

```
src/            analysis pipeline (scripts import helpers from each other, so keep them together)
src/legacy/     first-stage exploratory scripts, kept for the record; not used for the results above
results/        summary tables from the final runs (no per-person data)
docs/figures/   figures used in this README
```

## Methods summary

- **Preprocessing:** resampling to 250 Hz, bad-channel detection, 1–100 Hz band-pass, 60 Hz notch, average reference, extended-infomax ICA, component removal with mne-icalabel cross-checked against VEOG and ECG, bad-channel interpolation.
- **Features:** Welch PSD (2 s segments, 50% overlap) on 5 s windows; absolute (log10 µV²) and relative power in delta (1–4 Hz), theta (4–8), alpha (8–13), beta (13–30) and gamma (30–40 Hz); signal SD, variance and RMS.
- **Statistics:** one value per person; OLS with age and sex; HC3 robust SEs; Freedman–Lane permutation; Benjamini–Hochberg FDR across features.
- **Classification:** scaling fitted inside training folds; person-level LOSO; bootstrap CIs over persons; label-permutation tests that rerun the whole validation.

## Limitations

- Single site, single dataset, 77 people. No external validation set.
- One medication variable, recorded per session. Duration of treatment and drug type are not modelled.
- Band power is a simple feature set. Connectivity, aperiodic (1/f) or source-space features may carry more information.
- Prior studies reporting very high accuracy on similar data often do not clearly report subject-level validation. The leakage demonstration shows why that matters. It is not evidence about any specific published study.

## Authors

Project Exhibition 1 team, B.Tech Bioengineering, School of Biosciences, Engineering and Technology, VIT Bhopal University:

- Pari Jain
- Diya Thakur
- Jaya Thakur
- Alfrin S Varghese
- Harshwardhan Choudhary

**Supervisor:** Dr Afzal Hussain, Assistant Professor, School of Biosciences, Engineering and Technology, VIT Bhopal University

### Acknowledgements

Parts of the analysis code, the validation checks and this documentation were developed with help from Claude (Anthropic), an AI assistant. The authors chose the methods, checked every reported number against the result files and are responsible for the work.

### Presented at

- IEEE CIS Summer School 2026, IIT Indore (December 2026)
- Rastuc Labs Computational Neuroscience Workshop (CNW 2026), virtual (November 2026)

## Citation

If you use this code, please cite this repository (see [`CITATION.cff`](CITATION.cff)) and the dataset:

> Salisbury, D., Seebold, D. and Coffman, B. EEG: First Episode Psychosis vs. Control Resting Task 1. OpenNeuro, ds003944 v1.0.0. doi:10.18112/openneuro.ds003944.v1.0.0

The dataset's reference paper:

> Phalen, H., Coffman, B.A., Ghuman, A., Sejdić, E. and Salisbury, D.F. (2020). Non-negative matrix factorization reveals resting-state cortical alpha network abnormalities in the first-episode schizophrenia spectrum. *Biological Psychiatry: Cognitive Neuroscience and Neuroimaging*, 5(10), 961–970.

## Licence

Code: [MIT](LICENSE). Data: CC0, from OpenNeuro, not redistributed here.
