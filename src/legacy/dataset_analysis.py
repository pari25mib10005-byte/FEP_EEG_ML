import pandas as pd
import numpy as np

# ============================================================
# EEG FEATURE DATASET ANALYSIS
# ============================================================

INPUT_FILE = "results/eeg_features.csv"

print("=" * 70)
print("EEG FEATURE DATASET ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\n1. DATASET INFORMATION")
print("-" * 70)

print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# ------------------------------------------------------------
# 2. COLUMN INFORMATION
# ------------------------------------------------------------

print("\n2. COLUMNS")
print("-" * 70)

for i, column in enumerate(df.columns, 1):
    print(f"{i:2}. {column}")

# ------------------------------------------------------------
# 3. DATA TYPES
# ------------------------------------------------------------

print("\n3. DATA TYPES")
print("-" * 70)

print(df.dtypes)

# ------------------------------------------------------------
# 4. MISSING VALUES
# ------------------------------------------------------------

print("\n4. MISSING VALUES")
print("-" * 70)

missing = df.isnull().sum()

if missing.sum() == 0:
    print("No missing values found.")
else:
    print(missing[missing > 0])

# ------------------------------------------------------------
# 5. CHANNEL ANALYSIS
# ------------------------------------------------------------

print("\n5. CHANNEL ANALYSIS")
print("-" * 70)

print(f"Number of unique channels: {df['channel'].nunique()}")

print("\nChannels:")
print(df[['channel', 'channel_name']].drop_duplicates().to_string(index=False))

# ------------------------------------------------------------
# 6. WINDOW ANALYSIS
# ------------------------------------------------------------

print("\n6. WINDOW ANALYSIS")
print("-" * 70)

print(f"Number of unique windows: {df['window'].nunique()}")

print(f"Window range: {df['window'].min()} -> {df['window'].max()}")

# Expected relationship:
# rows = windows × channels

expected_rows = df['window'].nunique() * df['channel'].nunique()

print(f"\nExpected rows (windows × channels): {expected_rows}")
print(f"Actual rows: {len(df)}")

if expected_rows == len(df):
    print("Dataset structure is consistent.")
else:
    print("WARNING: Dataset structure is not perfectly rectangular.")

# ------------------------------------------------------------
# 7. DUPLICATE CHECK
# ------------------------------------------------------------

print("\n7. DUPLICATE CHECK")
print("-" * 70)

duplicates = df.duplicated().sum()

print(f"Duplicate rows: {duplicates}")

if duplicates == 0:
    print("No duplicate rows found.")
else:
    print("WARNING: Duplicate rows detected.")

# ------------------------------------------------------------
# 8. FEATURE STATISTICS
# ------------------------------------------------------------

feature_columns = [
    'mean',
    'std',
    'variance',
    'rms',
    'delta_power',
    'theta_power',
    'alpha_power',
    'beta_power',
    'gamma_power',
    'delta_relative',
    'theta_relative',
    'alpha_relative',
    'beta_relative',
    'gamma_relative'
]

print("\n8. FEATURE STATISTICS")
print("-" * 70)

stats = df[feature_columns].describe().T

print(
    stats[
        ['mean', 'std', 'min', 'max']
    ].to_string()
)

# ------------------------------------------------------------
# 9. RELATIVE BAND POWER CHECK
# ------------------------------------------------------------

relative_columns = [
    'delta_relative',
    'theta_relative',
    'alpha_relative',
    'beta_relative',
    'gamma_relative'
]

print("\n9. RELATIVE BAND POWER CHECK")
print("-" * 70)

relative_sum = df[relative_columns].sum(axis=1)

print(f"Minimum sum: {relative_sum.min():.6f}")
print(f"Maximum sum: {relative_sum.max():.6f}")
print(f"Average sum: {relative_sum.mean():.6f}")

if np.allclose(relative_sum, 1.0, atol=0.01):
    print("Relative band powers correctly sum approximately to 1.")
else:
    print("WARNING: Relative band powers do not consistently sum to 1.")

# ------------------------------------------------------------
# 10. CORRELATION ANALYSIS
# ------------------------------------------------------------

print("\n10. HIGHLY CORRELATED FEATURES")
print("-" * 70)

correlation = df[feature_columns].corr()

high_corr = []

for i in range(len(correlation.columns)):
    for j in range(i + 1, len(correlation.columns)):

        value = correlation.iloc[i, j]

        if abs(value) >= 0.90:
            high_corr.append(
                (
                    correlation.columns[i],
                    correlation.columns[j],
                    value
                )
            )

if high_corr:

    for feature1, feature2, value in high_corr:
        print(
            f"{feature1:20} <-> {feature2:20} "
            f"correlation = {value:.4f}"
        )

else:
    print("No feature pairs with correlation >= 0.90.")

# ------------------------------------------------------------
# 11. CHECK FOR INFINITE VALUES
# ------------------------------------------------------------

print("\n11. INFINITE VALUE CHECK")
print("-" * 70)

numeric_df = df[feature_columns]

infinite_values = np.isinf(numeric_df).sum().sum()

print(f"Infinite values: {infinite_values}")

# ------------------------------------------------------------
# 12. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATASET ANALYSIS COMPLETE")
print("=" * 70)

print(f"""
Rows                 : {len(df)}
Columns              : {len(df.columns)}
Unique windows       : {df['window'].nunique()}
Unique channels      : {df['channel'].nunique()}
Missing values       : {df.isnull().sum().sum()}
Duplicate rows       : {duplicates}
Infinite values      : {infinite_values}
""")

print("=" * 70)