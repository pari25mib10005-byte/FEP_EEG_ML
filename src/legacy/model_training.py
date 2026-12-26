"""
MODEL TRAINING PREPARATION
FEP EEG ML Project

Purpose:
1. Load the extracted feature dataset
2. Check whether a supervised target/label exists
3. Prepare X and y if labels are available
4. Prevent accidental training when labels are missing
"""

import os
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Expected feature dataset
FEATURE_FILE = os.path.join(
    RESULTS_DIR,
    "eeg_features_all.csv"
)



# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("FEP EEG - MODEL TRAINING PREPARATION")
print("=" * 70)


# ============================================================
# CHECK FEATURE FILE
# ============================================================

if not os.path.exists(FEATURE_FILE):
    print("\nERROR: Feature dataset not found.")
    print(f"Expected location:\n{FEATURE_FILE}")
    print("\nRun feature extraction first.")
    raise SystemExit(1)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading feature dataset...")

df = pd.read_csv(FEATURE_FILE)

print(f"Dataset shape: {df.shape}")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")


# ============================================================
# DISPLAY COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("AVAILABLE COLUMNS")
print("=" * 70)

for i, column in enumerate(df.columns, start=1):
    print(f"{i:3}. {column}")


# ============================================================
# FIND POSSIBLE LABEL COLUMNS
# ============================================================

possible_label_columns = [
    "label",
    "Label",
    "class",
    "Class",
    "diagnosis",
    "Diagnosis",
    "group",
    "Group",
    "target",
    "Target"
]

found_labels = [
    column for column in possible_label_columns
    if column in df.columns
]


# ============================================================
# CHECK LABEL
# ============================================================

print("\n" + "=" * 70)
print("SUPERVISED LEARNING TARGET CHECK")
print("=" * 70)

if not found_labels:

    print("\nNO SUPERVISED LEARNING TARGET FOUND.")

    print("\nCurrent dataset contains EEG features, but")
    print("there is no confirmed diagnosis/class label.")

    print("\nCurrent subjects detected:")

    if "subject_id" in df.columns:
        print(df["subject_id"].unique())
    elif "subject" in df.columns:
        print(df["subject"].unique())
    else:
        print("Subject ID column not found.")

    print("\nIMPORTANT:")
    print("Do NOT assign labels manually unless the dataset")
    print("documentation confirms the diagnosis/group.")

    print("\nNEXT STEP:")
    print("Obtain the official subject diagnosis/group information.")
    print("For example:")

    print("""
    Subject ID       Label
    ----------------------
    sub-1824         FEP
    sub-2223         FEP
    control-XXXX     CONTROL
    """)

    print("\nA supervised classifier requires at least two")
    print("meaningful classes/groups.")

    print("\nPossible models AFTER labels are available:")
    print("  1. Logistic Regression")
    print("  2. Random Forest")
    print("  3. SVM")
    print("  4. XGBoost")

    print("\n" + "=" * 70)
    print("MODEL TRAINING STOPPED SAFELY")
    print("=" * 70)

    raise SystemExit(0)


# ============================================================
# LABEL FOUND
# ============================================================

label_column = found_labels[0]

print(f"\nLabel column found: {label_column}")

print("\nClass distribution:")
print(df[label_column].value_counts(dropna=False))


# ============================================================
# REMOVE INVALID LABEL ROWS
# ============================================================

df = df.dropna(subset=[label_column]).copy()


# ============================================================
# CREATE X AND y
# ============================================================

y = df[label_column]

columns_to_remove = [
    label_column,
    "subject_id",
    "subject",
    "channel",
    "window"
]

feature_columns = [
    column
    for column in df.columns
    if column not in columns_to_remove
]

X = df[feature_columns]


# ============================================================
# NUMERIC FEATURES ONLY
# ============================================================

X = X.select_dtypes(include=[np.number])


# ============================================================
# FINAL CHECK
# ============================================================

print("\n" + "=" * 70)
print("ML DATASET READY")
print("=" * 70)

print(f"Samples: {len(X)}")
print(f"Features: {X.shape[1]}")
print(f"Classes: {y.nunique()}")

print("\nFeatures selected:")
for feature in X.columns:
    print(f"  - {feature}")

print("\nClass distribution:")
print(y.value_counts())


# ============================================================
# VALIDATION
# ============================================================

if y.nunique() < 2:
    print("\nERROR:")
    print("Only one class is present.")
    print("At least two classes are required for classification.")
    raise SystemExit(1)


print("\nDataset is ready for model training.")

print("=" * 70)
print("MODEL TRAINING PREPARATION COMPLETE")
print("=" * 70)