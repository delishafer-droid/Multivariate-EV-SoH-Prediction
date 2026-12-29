"""
all_models.py - every model of the project in ONE file (Review 2 + Review 3).

Task A  regression      : predict cycle-wise State of Health (SoH, a number)
Task B  classification  : predict health class (0 healthy >=0.90, 1 degraded 0.80-0.90, 2 end-of-life <0.80)
Task C  unsupervised    : PCA, K-Means, hierarchical clustering (exploratory; no labels used)

Validation: grouped K-fold with K = number of cells (= leave-one-cell-out), so a test cell is never seen in training.
Optional --shuffled adds ordinary shuffled 5-fold to show how much it inflates the results (leakage).

Usage (run from the project folder that contains data/processed/):
    python scripts/all_models.py nasa
    python scripts/all_models.py calce
    python scripts/all_models.py both --shuffled
Outputs: results/all_<dataset>_regression.csv, results/all_<dataset>_classification.csv, results/all_<dataset>_summary.csv,
         results/all_<dataset>_unsupervised.csv
"""
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Perceptron
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.cluster import KMeans
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_recall_fscore_support,
                             silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score)

SEED = 0
S = StandardScaler

# ----------------------------------------------------------------------------------------------------------------------
# 1. DATA: one row per discharge cycle (built earlier by build_dataset.py -> data/processed/<dataset>.csv)
# ----------------------------------------------------------------------------------------------------------------------
FEATURES = {
    "nasa":  ["v_mean", "v_std", "i_mean", "t_mean", "t_max", "t_rise", "chg_cc", "chg_cv", "chg_time", "re", "rct", "cycle"],
    "calce": ["v_mean", "v_std", "i_mean", "chg_cc", "chg_cv", "chg_time", "ir", "cycle"],
}

def health_class(soh):
    """0 healthy (SoH >= 0.90), 1 degraded (0.80-0.90), 2 end-of-life (< 0.80)."""
    soh = np.asarray(soh)
    return np.select([soh >= 0.90, soh >= 0.80], [0, 1], default=2)

# ----------------------------------------------------------------------------------------------------------------------
# 2. REGRESSION MODELS (target = SoH)
# ----------------------------------------------------------------------------------------------------------------------
REGRESSORS = {
    "Linear Regression":        lambda: make_pipeline(S(), LinearRegression()),
    "Random Forest":            lambda: RandomForestRegressor(200, min_samples_leaf=2, random_state=SEED, n_jobs=1),
    "XGBoost":                  lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED, n_jobs=1),
    "LightGBM":                 lambda: LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05, random_state=SEED, verbose=-1, n_jobs=1),
    "SVR":                      lambda: make_pipeline(S(), SVR(C=10, epsilon=0.01)),
    "KNN regressor (k=5)":      lambda: make_pipeline(S(), KNeighborsRegressor(5)),
    "Decision Tree regressor":  lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=SEED),
    "ANN regressor (MLP 32-16)": lambda: TransformedTargetRegressor(          # target is scaled, otherwise the MLP underfits
        regressor=make_pipeline(S(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000, random_state=SEED)),
        transformer=StandardScaler()),
    "PCA + Linear Regression":  lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), LinearRegression()),
}

# ----------------------------------------------------------------------------------------------------------------------
# 3. CLASSIFICATION MODELS (target = health class)
# ----------------------------------------------------------------------------------------------------------------------
CLASSIFIERS = {
    # linear
    "Logistic Regression":      lambda: make_pipeline(S(), LogisticRegression(max_iter=3000, class_weight="balanced")),
    "Perceptron":               lambda: make_pipeline(S(), Perceptron(max_iter=1000, tol=1e-3, class_weight="balanced", random_state=SEED)),
    # instance based
    "KNN (k=5)":                lambda: make_pipeline(S(), KNeighborsClassifier(5)),
    # naive Bayes
    "Gaussian NB":              lambda: make_pipeline(S(), GaussianNB()),
    "Multinomial NB":           lambda: make_pipeline(MinMaxScaler(clip=True), MultinomialNB()),   # needs non-negative inputs
    "Bernoulli NB":             lambda: make_pipeline(S(), BernoulliNB(binarize=0.0)),            # binarised at the training mean
    # SVM kernels
    "SVM linear":               lambda: make_pipeline(S(), SVC(kernel="linear", C=1, class_weight="balanced")),
    "SVM poly (deg 3)":         lambda: make_pipeline(S(), SVC(kernel="poly", degree=3, C=1, class_weight="balanced")),
    "SVM RBF":                  lambda: make_pipeline(S(), SVC(kernel="rbf", C=1, class_weight="balanced")),
    "SVM sigmoid":              lambda: make_pipeline(S(), SVC(kernel="sigmoid", C=1, class_weight="balanced")),
    # trees and ensembles
    "Decision Tree (Gini)":     lambda: DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    "Decision Tree (Entropy)":  lambda: DecisionTreeClassifier(criterion="entropy", max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    "Random Forest (Gini)":     lambda: RandomForestClassifier(200, criterion="gini", min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1),
    "Random Forest (Entropy)":  lambda: RandomForestClassifier(200, criterion="entropy", min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1),
    "XGBoost":                  lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED, n_jobs=1),
    "LightGBM":                 lambda: LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=1),
    # neural network
    "ANN (MLP 32-16)":          lambda: make_pipeline(S(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000, random_state=SEED)),
    # PCA front-end (keeps 95% of the variance)
    "PCA + KNN":                lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), KNeighborsClassifier(5)),
    "PCA + SVM RBF":            lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), SVC(kernel="rbf", C=1, class_weight="balanced")),
    "PCA + Random Forest":      lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1)),
}

# ----------------------------------------------------------------------------------------------------------------------
# 4. EVALUATION (grouped K-fold; every scaler / PCA is fitted inside the training fold only)
# ----------------------------------------------------------------------------------------------------------------------
def make_splits(df, kind):
    if kind == "grouped":      # K = number of cells -> leave-one-cell-out
        return GroupKFold(df.cell.nunique()).split(df, groups=df.cell)
    return KFold(5, shuffle=True, random_state=SEED).split(df)      # "shuffled": leaky, comparison only

def evaluate(df, feats, kind):
    y, c = df.soh.values, health_class(df.soh.values)
    reg_rows, clf_rows = [], []
    for fold, (tr, te) in enumerate(make_splits(df, kind)):
        tag = df.iloc[te].cell.iloc[0] if kind == "grouped" else f"fold{fold}"
        Xtr, Xte = df.iloc[tr][feats], df.iloc[te][feats]
        for name, make in REGRESSORS.items():
            p = make().fit(Xtr, y[tr]).predict(Xte)
            mse = mean_squared_error(y[te], p)
            reg_rows.append(dict(validation=kind, fold=tag, model=name, MAE=mean_absolute_error(y[te], p), MSE=mse, RMSE=mse ** 0.5, R2=r2_score(y[te], p)))
        for name, make in CLASSIFIERS.items():
            p = make().fit(Xtr, c[tr]).predict(Xte)
            pr, rc, f1, _ = precision_recall_fscore_support(c[te], p, average="macro", zero_division=0)
            clf_rows.append(dict(validation=kind, fold=tag, model=name, Accuracy=accuracy_score(c[te], p), Precision=pr, Recall=rc, F1=f1))
        print(f"  [{kind}] fold {tag} done", flush=True)
    return pd.DataFrame(reg_rows), pd.DataFrame(clf_rows)

# ----------------------------------------------------------------------------------------------------------------------
# 5. UNSUPERVISED: PCA and clustering on the standardised operating features (cycle number excluded)
# ----------------------------------------------------------------------------------------------------------------------
def unsupervised(df, feats):
    f = [x for x in feats if x != "cycle"]
    X = S().fit_transform(df[f]); cls, cell = health_class(df.soh.values), df.cell.values
    ev = PCA().fit(X).explained_variance_ratio_
    rows = [dict(analysis="PCA", item=f"PC{i+1}", value=v, extra=f"cumulative={np.cumsum(ev)[i]:.3f}") for i, v in enumerate(ev)]
    Z = linkage(X, "ward")
    for k in range(2, 9):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        for meth, lab in [("K-Means", km.labels_), ("Hierarchical (Ward)", fcluster(Z, k, "maxclust"))]:
            row = dict(analysis="clustering", item=f"{meth}, k={k}", silhouette=silhouette_score(X, lab), davies_bouldin=davies_bouldin_score(X, lab),
                       calinski_harabasz=calinski_harabasz_score(X, lab))
            if k == 3:    # compare with the 3 health classes and with the cell identity
                row.update(ARI_vs_health_class=adjusted_rand_score(cls, lab), NMI_vs_health_class=normalized_mutual_info_score(cls, lab),
                           ARI_vs_cell=adjusted_rand_score(cell, lab), NMI_vs_cell=normalized_mutual_info_score(cell, lab))
            rows.append(row)
    return pd.DataFrame(rows)

# ----------------------------------------------------------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------------------------------------------------------
def run(ds, shuffled):
    feats = FEATURES[ds]
    df = pd.read_csv(f"data/processed/{ds}.csv").dropna(subset=feats).reset_index(drop=True)
    print(f"{ds}: {len(df)} cycles, {df.cell.nunique()} cells; {len(REGRESSORS)} regressors, {len(CLASSIFIERS)} classifiers", flush=True)
    R, C = [], []
    for kind in (["grouped", "shuffled"] if shuffled else ["grouped"]):
        r, c = evaluate(df, feats, kind); R.append(r); C.append(c)
    R, C = pd.concat(R), pd.concat(C)
    R.to_csv(f"results/all_{ds}_regression.csv", index=False); C.to_csv(f"results/all_{ds}_classification.csv", index=False)
    unsupervised(df, feats).round(4).to_csv(f"results/all_{ds}_unsupervised.csv", index=False)
    g = lambda d, cols: d[d.validation == "grouped"].groupby("model")[cols].agg(["mean", "std"]).round(4)
    print(f"\n===== {ds.upper()} regression (leave-one-cell-out, mean/std over cells)"); print(g(R, ["MAE", "RMSE", "R2"]).sort_values(("RMSE", "mean")).to_string())
    print(f"\n===== {ds.upper()} classification (macro-averaged)"); print(g(C, ["Accuracy", "Precision", "Recall", "F1"]).sort_values(("F1", "mean"), ascending=False).to_string())
    pd.concat([R[R.validation == "grouped"].groupby("model")[["MAE", "MSE", "RMSE", "R2"]].mean().assign(task="regression"),
               C[C.validation == "grouped"].groupby("model")[["Accuracy", "Precision", "Recall", "F1"]].mean().assign(task="classification")]).round(4)\
      .to_csv(f"results/all_{ds}_summary.csv")

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    which = args[0] if args else "both"
    for ds in (["nasa", "calce"] if which == "both" else [which]):
        run(ds, shuffled="--shuffled" in sys.argv)
