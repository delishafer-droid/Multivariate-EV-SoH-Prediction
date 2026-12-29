# Results summary (auto-generated from results/*.csv)

All numbers: mean ± std over held-out cells (grouped K-fold with K = number of cells = leave-one-cell-out) unless stated. SoH in fractional units (0.01 = 1 percentage point). Models use fixed, untuned hyperparameters.

## Table 1. Datasets

| Dataset | Cells | Cycles used | Chemistry / format | Features available |
|---|---|---|---|---|
| NASA PCoE | 4 (B0005, B0006, B0007, B0018) | 636 | 18650 Li-ion, 2 Ah, 24 °C, 2 A discharge | voltage, current, temperature, charge CC/CV times, Re, Rct, cycle |
| CALCE CS2 | 6 (CS2_33-38) | 3915 (truncated at SoH < 0.70) | prismatic LCO, 1.1 Ah, 0.5C / 1C discharge | voltage, current, internal resistance, charge CC/CV times, cycle (no temperature) |

## NASA - regression (leave-one-cell-out, primary features)

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| LightGBM | 0.0229 ± 0.0146 | 0.00109 | 0.0291 ± 0.0181 | 0.905 ± 0.079 |
| Linear Regression | 0.0196 ± 0.0047 | 0.00054 | 0.0230 ± 0.0042 | 0.938 ± 0.036 |
| Random Forest | 0.0235 ± 0.0134 | 0.00108 | 0.0295 ± 0.0168 | 0.904 ± 0.074 |
| SVR | 0.0515 ± 0.0340 | 0.00542 | 0.0622 ± 0.0455 | 0.558 ± 0.436 |
| XGBoost | 0.0228 ± 0.0134 | 0.00107 | 0.0295 ± 0.0164 | 0.901 ± 0.076 |

## NASA - classification (leave-one-cell-out; classes: healthy ≥0.90, degraded 0.80-0.90, EOL <0.80; macro-averaged)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| LightGBM | 0.851 ± 0.052 | 0.843 ± 0.098 | 0.803 ± 0.063 | 0.797 ± 0.080 |
| Logistic Regression | 0.806 ± 0.129 | 0.844 ± 0.078 | 0.775 ± 0.109 | 0.754 ± 0.147 |
| Random Forest | 0.877 ± 0.061 | 0.878 ± 0.064 | 0.838 ± 0.061 | 0.836 ± 0.071 |
| SVM | 0.826 ± 0.072 | 0.855 ± 0.068 | 0.819 ± 0.061 | 0.801 ± 0.081 |
| XGBoost | 0.853 ± 0.047 | 0.838 ± 0.084 | 0.820 ± 0.068 | 0.808 ± 0.077 |

## NASA - validation scheme comparison (RMSE and classification accuracy, mean over folds)

| Model | RMSE shuffled K-fold | RMSE grouped by cell | Inflation (x) |
|---|---|---|---|
| LightGBM | 0.0074 | 0.0291 | 3.9 |
| Linear Regression | 0.0114 | 0.0230 | 2.0 |
| Random Forest | 0.0093 | 0.0295 | 3.2 |
| SVR | 0.0089 | 0.0622 | 7.0 |
| XGBoost | 0.0070 | 0.0295 | 4.2 |

| Classifier | Accuracy shuffled K-fold | Accuracy grouped by cell |
|---|---|---|
| LightGBM | 0.980 | 0.851 |
| Logistic Regression | 0.961 | 0.806 |
| Random Forest | 0.975 | 0.877 |
| SVM | 0.964 | 0.826 |
| XGBoost | 0.981 | 0.853 |

## NASA - feature ablation (RMSE, grouped by cell)

| Model | primary | + discharge duration | − cycle number |
|---|---|---|---|
| LightGBM | 0.0291 | 0.0358 | 0.0345 |
| Linear Regression | 0.0230 | 0.0398 | 0.0384 |
| Random Forest | 0.0295 | 0.0350 | 0.0323 |
| SVR | 0.0622 | 0.0585 | 0.0668 |
| XGBoost | 0.0295 | 0.0356 | 0.0327 |

## CALCE - regression (leave-one-cell-out, primary features)

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| LightGBM | 0.0087 ± 0.0037 | 0.00014 | 0.0111 ± 0.0047 | 0.971 ± 0.022 |
| Linear Regression | 0.0132 ± 0.0012 | 0.00030 | 0.0170 ± 0.0026 | 0.936 ± 0.016 |
| Random Forest | 0.0087 ± 0.0031 | 0.00014 | 0.0115 ± 0.0038 | 0.970 ± 0.016 |
| SVR | 0.0214 ± 0.0217 | 0.00131 | 0.0275 ± 0.0257 | 0.751 ± 0.340 |
| XGBoost | 0.0085 ± 0.0043 | 0.00015 | 0.0111 ± 0.0056 | 0.970 ± 0.030 |

## CALCE - classification (leave-one-cell-out; classes: healthy ≥0.90, degraded 0.80-0.90, EOL <0.80; macro-averaged)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| LightGBM | 0.908 ± 0.026 | 0.916 ± 0.030 | 0.893 ± 0.052 | 0.896 ± 0.043 |
| Logistic Regression | 0.774 ± 0.159 | 0.745 ± 0.262 | 0.767 ± 0.215 | 0.739 ± 0.238 |
| Random Forest | 0.926 ± 0.032 | 0.929 ± 0.029 | 0.915 ± 0.053 | 0.917 ± 0.044 |
| SVM | 0.772 ± 0.216 | 0.744 ± 0.304 | 0.745 ± 0.265 | 0.711 ± 0.308 |
| XGBoost | 0.915 ± 0.038 | 0.922 ± 0.034 | 0.898 ± 0.061 | 0.902 ± 0.053 |

## CALCE - validation scheme comparison (RMSE and classification accuracy, mean over folds)

| Model | RMSE shuffled K-fold | RMSE grouped by cell | Inflation (x) |
|---|---|---|---|
| LightGBM | 0.0044 | 0.0111 | 2.5 |
| Linear Regression | 0.0160 | 0.0170 | 1.1 |
| Random Forest | 0.0045 | 0.0115 | 2.6 |
| SVR | 0.0068 | 0.0275 | 4.0 |
| XGBoost | 0.0045 | 0.0111 | 2.5 |

| Classifier | Accuracy shuffled K-fold | Accuracy grouped by cell |
|---|---|---|
| LightGBM | 0.978 | 0.908 |
| Logistic Regression | 0.909 | 0.774 |
| Random Forest | 0.978 | 0.926 |
| SVM | 0.953 | 0.772 |
| XGBoost | 0.977 | 0.915 |

## CALCE - feature ablation (RMSE, grouped by cell)

| Model | primary | + discharge duration | − cycle number |
|---|---|---|---|
| LightGBM | 0.0111 | 0.0106 | 0.0166 |
| Linear Regression | 0.0170 | 0.0203 | 0.0246 |
| Random Forest | 0.0115 | 0.0093 | 0.0162 |
| SVR | 0.0275 | 0.0280 | 0.0332 |
| XGBoost | 0.0111 | 0.0105 | 0.0198 |

## Bootstrap 95% CIs (resampling held-out cells, pooled out-of-fold predictions; 500 resamples)

| Dataset | Task | Model | Metric | Estimate | 95% CI |
|---|---|---|---|---|---|
| nasa | clf | LightGBM | Accuracy | 0.855 | [0.812, 0.890] |
| nasa | clf | LightGBM | Macro-F1 | 0.839 | [0.740, 0.881] |
| nasa | clf | Logistic Regression | Accuracy | 0.814 | [0.703, 0.914] |
| nasa | clf | Logistic Regression | Macro-F1 | 0.785 | [0.652, 0.867] |
| nasa | clf | Random Forest | Accuracy | 0.882 | [0.819, 0.920] |
| nasa | clf | Random Forest | Macro-F1 | 0.868 | [0.793, 0.913] |
| nasa | clf | SVM | Accuracy | 0.829 | [0.787, 0.900] |
| nasa | clf | SVM | Macro-F1 | 0.812 | [0.753, 0.886] |
| nasa | clf | XGBoost | Accuracy | 0.857 | [0.816, 0.887] |
| nasa | clf | XGBoost | Macro-F1 | 0.848 | [0.761, 0.880] |
| nasa | reg | LightGBM | RMSE | 0.033 | [0.016, 0.050] |
| nasa | reg | LightGBM | R2 | 0.909 | [0.828, 0.973] |
| nasa | reg | Linear Regression | RMSE | 0.023 | [0.019, 0.026] |
| nasa | reg | Linear Regression | R2 | 0.956 | [0.909, 0.971] |
| nasa | reg | Random Forest | RMSE | 0.033 | [0.017, 0.046] |
| nasa | reg | Random Forest | R2 | 0.910 | [0.852, 0.967] |
| nasa | reg | SVR | RMSE | 0.075 | [0.036, 0.116] |
| nasa | reg | SVR | R2 | 0.536 | [0.085, 0.858] |
| nasa | reg | XGBoost | RMSE | 0.033 | [0.017, 0.045] |
| nasa | reg | XGBoost | R2 | 0.911 | [0.854, 0.969] |
| calce | clf | LightGBM | Accuracy | 0.907 | [0.889, 0.924] |
| calce | clf | LightGBM | Macro-F1 | 0.909 | [0.888, 0.927] |
| calce | clf | Logistic Regression | Accuracy | 0.781 | [0.654, 0.858] |
| calce | clf | Logistic Regression | Macro-F1 | 0.789 | [0.646, 0.863] |
| calce | clf | Random Forest | Accuracy | 0.924 | [0.898, 0.949] |
| calce | clf | Random Forest | Macro-F1 | 0.927 | [0.899, 0.950] |
| calce | clf | SVM | Accuracy | 0.784 | [0.632, 0.916] |
| calce | clf | SVM | Macro-F1 | 0.790 | [0.616, 0.915] |
| calce | clf | XGBoost | Accuracy | 0.913 | [0.889, 0.944] |
| calce | clf | XGBoost | Macro-F1 | 0.915 | [0.886, 0.945] |
| calce | reg | LightGBM | RMSE | 0.012 | [0.008, 0.016] |
| calce | reg | LightGBM | R2 | 0.971 | [0.952, 0.984] |
| calce | reg | Linear Regression | RMSE | 0.017 | [0.015, 0.019] |
| calce | reg | Linear Regression | R2 | 0.938 | [0.926, 0.948] |
| calce | reg | Random Forest | RMSE | 0.012 | [0.009, 0.014] |
| calce | reg | Random Forest | R2 | 0.970 | [0.958, 0.981] |
| calce | reg | SVR | RMSE | 0.035 | [0.010, 0.050] |
| calce | reg | SVR | R2 | 0.745 | [0.488, 0.976] |
| calce | reg | XGBoost | RMSE | 0.012 | [0.008, 0.016] |
| calce | reg | XGBoost | R2 | 0.970 | [0.947, 0.986] |

## Cross-dataset (shared relative features; single run)

| Direction | Model | RMSE | R² |
|---|---|---|---|
| nasa->calce | Linear Regression | 0.361 | -26.59 |
| nasa->calce | Random Forest | 0.058 | 0.28 |
| nasa->calce | XGBoost | 0.061 | 0.21 |
| nasa->calce | LightGBM | 0.057 | 0.30 |
| nasa->calce | SVR | 0.180 | -5.83 |
| calce->nasa | Linear Regression | 0.264 | -4.79 |
| calce->nasa | Random Forest | 0.053 | 0.77 |
| calce->nasa | XGBoost | 0.101 | 0.16 |
| calce->nasa | LightGBM | 0.070 | 0.59 |
| calce->nasa | SVR | 0.097 | 0.22 |

| Direction | Classifier | Accuracy | Macro-F1 |
|---|---|---|---|
| nasa->calce | Logistic Regression | 0.482 | 0.366 |
| nasa->calce | Random Forest | 0.623 | 0.578 |
| nasa->calce | XGBoost | 0.609 | 0.561 |
| nasa->calce | LightGBM | 0.604 | 0.573 |
| nasa->calce | SVM | 0.803 | 0.814 |
| calce->nasa | Logistic Regression | 0.475 | 0.441 |
| calce->nasa | Random Forest | 0.550 | 0.492 |
| calce->nasa | XGBoost | 0.418 | 0.345 |
| calce->nasa | LightGBM | 0.344 | 0.231 |
| calce->nasa | SVM | 0.376 | 0.283 |

## SHAP: mean |SHAP value| (XGBoost, held-out cells)

|                                  |     nasa |    calce |
|:---------------------------------|---------:|---------:|
| Mean discharge voltage           |   0.0685 |   0.0034 |
| Mean discharge current           |   0.0137 |   0.0011 |
| Cycle number                     |   0.0135 |   0.0395 |
| Charge CC time                   |   0.0124 |   0.0169 |
| Charge-transfer resistance (Rct) |   0.0038 | nan      |
| Electrolyte resistance (Re)      |   0.0022 | nan      |
| Discharge voltage std            |   0.0012 |   0.0003 |
| Mean temperature                 |   0.0006 | nan      |
| Temperature rise                 |   0.0005 | nan      |
| Charge CV time                   |   0.0005 |   0.0008 |
| Max temperature                  |   0.0004 | nan      |
| Total charge time                |   0.0004 |   0.0049 |
| Internal resistance              | nan      |   0.0016 |