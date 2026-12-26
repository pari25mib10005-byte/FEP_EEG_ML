# LOSO classification and age/sex-adjusted alpha regression

Input: `results/ica/features_global_w5s.csv` · 77 persons (FEP 47, control 30) · 13 features (std, variance, rms, delta_relative, theta_relative, alpha_relative, beta_relative, gamma_relative, log_delta_power_uV2, log_theta_power_uV2, log_alpha_power_uV2, log_beta_power_uV2, log_gamma_power_uV2)

## 1. Leave-one-subject-out logistic regression

| Metric | Value | 95% CI (bootstrap, persons) |
|---|---|---|
| Balanced accuracy | 0.592 | 0.479 – 0.700 |
| ROC-AUC | 0.609 | 0.482 – 0.730 |
| Sensitivity (FEP found) | 0.617 | 0.476 – 0.750 |
| Specificity (controls found) | 0.567 | 0.393 – 0.733 |
| Confusion | FEP correct 29/47, controls correct 17/30 | |
| Permutation p, balanced accuracy (5000 shuffles) | 0.1020 | |
| Permutation p, ROC-AUC | 0.0890 | |
| Null balanced accuracy: mean / 95th percentile | 0.499 / 0.615 | |

The null is centred near 0.5, so leave-one-out bias is negligible here.

## 2. Alpha ~ FEP + age + sex (one row per person, alpha z-scored)

| Alpha measure | n (FEP/ctrl) | Unadjusted (SD) | Adjusted FEP − control (SD) | 95% CI | p | p (HC3) | p (permutation) | age p | sex p |
|---|---|---|---|---|---|---|---|---|---|
| global_abs_alpha | 77 (47/30) | -0.56 (p 0.015) | -0.50 | -0.95 to -0.06 | 0.0275 | 0.0312 | 0.0242 | 0.148 | 0.203 |
| global_rel_alpha | 77 (47/30) | -0.49 (p 0.035) | -0.50 | -0.96 to -0.04 | 0.0346 | 0.0407 | 0.0342 | 0.500 | 0.365 |
| post_abs_alpha | 77 (47/30) | -0.62 (p 0.008) | -0.56 | -1.00 to -0.12 | 0.0142 | 0.0160 | 0.0136 | 0.089 | 0.389 |
| post_rel_alpha | 77 (47/30) | -0.53 (p 0.021) | -0.55 | -1.01 to -0.09 | 0.0193 | 0.0224 | 0.0222 | 0.497 | 0.238 |

Negative = lower alpha in FEP. Permutation = Freedman–Lane (5000 shuffles), valid with covariates.

Run time 15.6 min.
