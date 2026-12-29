# Multivariate-EV-SoH-Prediction
Machine learning estimation of the **State of Health (SoH)** of lithium-ion cells from multivariate operating data
(voltage, current, temperature, charge-phase times, resistance, cycle number), validated on cells the models have never seen.

> **SoH** = discharge capacity at cycle *k* / initial capacity of the same cell. Each model estimates the SoH of the *current* cycle;
> it does not forecast future degradation or remaining useful life.

## What is in this project
- **Two tasks:** regression (SoH value) and 3-class health classification (healthy ≥ 0.90, degraded 0.80–0.90, end-of-life < 0.80).
- **Datasets:** NASA PCoE (4 cells, 636 cycles) and CALCE CS2 (6 cells, 3,915 cycles, truncated at 70 % SoH). See [`data/README.md`](data/README.md).
- **Models:** linear/logistic regression, random forest, XGBoost, LightGBM, SVR/SVM (4 kernels), KNN, Naïve Bayes (Gaussian, Multinomial, Bernoulli),
  decision trees (Gini vs entropy), ANN (MLP), perceptron, PCA front-ends.
- **Unsupervised analysis:** PCA, K-Means, hierarchical (Ward) clustering with internal and external evaluation.
- **Validation:** grouped K-fold with K = number of cells (leave-one-cell-out); shuffled K-fold only to show leakage; bootstrap confidence intervals that resample cells.
- **Metrics:** MAE, MSE, RMSE, R², accuracy, precision, recall, F1, confusion matrix. **Explainability:** SHAP.


## Research Objectives: 
- 1. To analyse and preprocess multivariate battery operating data from NASA and CALCE datasets to identify important features related to EV battery degradation.

- 2. To develop and optimise machine learning models using PCA for accurate prediction of Electric Vehicle Battery State of Health (SoH).

- 3. To evaluate and interpret model performance using appropriate metrics, battery-level validation, and SHAP analysis to identify the most influential battery degradation factors.

## Repository structure
```
ev-battery-soh/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md              how to download the raw datasets
│   ├── raw/                   (not tracked) NASA and CALCE files
│   ├── interim/               (not tracked) parsed CALCE pickles
│   └── processed/             nasa.csv, calce.csv  (one row per discharge cycle)
├── src/
│   ├── loaders.py             raw files -> per-cycle features, SoH
│   ├── models.py              regression / classification models and feature sets
│   ├── models_r3.py           KNN, Naive Bayes, SVM kernels, trees, ANN, PCA pipelines
│   └── metrics.py             all evaluation metrics, K-fold and bootstrap helpers
├── scripts/                   run everything from the repository root
│   ├── parse_calce_xlsx.py    CALCE xlsx -> data/interim (slow step)
│   ├── build_dataset.py       -> data/processed
│   ├── run_experiments.py     regression + classification, grouped / shuffled K-fold
│   ├── analysis.py            bootstrap CIs, confusion matrices, cross-dataset, figures
│   ├── shap_analysis.py       SHAP importance
│   ├── make_tables.py, make_model_graphs.py
│   ├── review3.py             PCA, clustering, KNN, NB, SVM, trees, ANN (all in one file)
│   ├── all_models.py          every model in one file
│   └── train_final.py, predict.py   save a model and predict on new cycles
├── results/                   metric tables (csv) and figures/
├── reports/                   RESULTS_SUMMARY.md, RESULTS_R3_SUMMARY.md
├── docs/index.html            browser demo (SoH estimator + graphs)
└── models/                    (not tracked) saved models
```

## Quick start
```bash
git clone https://github.com/<your-username>/ev-battery-soh.git
cd ev-battery-soh
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# the processed CSVs are included, so you can run the models straight away:
python scripts/all_models.py both            # add --shuffled to show the leakage effect
python scripts/review3.py                    # PCA, clustering, extra classifiers, figures, tables
```

### Rebuild everything from the raw data
```bash
# 1. download the data as described in data/README.md
python scripts/parse_calce_xlsx.py CS2_33 CS2_34 CS2_35 CS2_36 CS2_37 CS2_38   # ~4 min
python scripts/build_dataset.py
python scripts/run_experiments.py nasa && python scripts/run_experiments.py calce
python scripts/analysis.py
python scripts/shap_analysis.py
python scripts/make_model_graphs.py && python scripts/make_tables.py
python scripts/review3.py
```
Run every command **from the repository root**; the scripts use relative paths.

### Use a trained model
```bash
python scripts/train_final.py nasa           # saves models/nasa_final.joblib
python scripts/predict.py nasa my_cycles.csv # CSV with the model's feature columns
```
Features must be computed exactly as in `src/loaders.py` (same definitions and units).

## Browser demo
`docs/index.html` is a self-contained page (no server needed): open it in a browser. It runs a linear SoH model in JavaScript, with real example
cycles from an unseen cell and charts of the results. To host it, enable **Settings → Pages → Deploy from a branch → `main` / `/docs`**.

## Key results (leave-one-cell-out)
| Dataset | Best regressor | RMSE | R² | Best classifier | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| NASA PCoE | Linear Regression | 0.0230 | 0.938 | Random Forest | 0.877 | 0.836 |
| CALCE CS2 | LightGBM | 0.0111 | 0.971 | Random Forest | 0.926 | 0.917 |

- Shuffled K-fold understates the error by about 2–7×, for example random forest RMSE 0.0093 (shuffled) vs 0.0295 (by cell) on NASA.
- Cross-dataset transfer (train on one dataset, test on the other) is weak and unstable.
- Hyperparameters are **not tuned**. Numbers may differ in the second decimal with other package versions; full tables are in [`reports/`](reports/).

## Limitations
Laboratory cells only (4 and 6 cells, so wide confidence intervals), cell-level not pack-level, untuned hyperparameters, no deep learning in the main study,
and weak cross-dataset transfer. On NASA the importance of mean discharge voltage is partly caused by different discharge cut-off voltages between cells.

## Data sources and citation
- B. Saha and K. Goebel (2007), *Battery Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center.
- CALCE Battery Research Group, University of Maryland: https://calce.umd.edu/data (cite the CALCE articles listed there).

## Authors
Pranav Ram P, Sagaya Delisha Fernando, Angana Neogi: SRM Institute of Science and Technology, School of Computing.

## License
Code is released under the MIT License (see `LICENSE`). The datasets have their own terms; see `data/README.md`.
