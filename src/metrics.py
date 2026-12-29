"""All evaluation metrics used in the project (regression, classification, bootstrap, cross-validation)."""
import numpy as np, pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, max_error,
    mean_absolute_percentage_error, accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay)
from sklearn.model_selection import GroupKFold, KFold

# ---------------- Regression (SoH is continuous) ----------------
def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_true, y_pred),
            "MAPE_%": 100 * mean_absolute_percentage_error(y_true, y_pred),
            "MaxError": max_error(y_true, y_pred)}

# ---------------- Classification (health class: 0 healthy, 1 degraded, 2 end-of-life) ----------------
def health_class(soh):
    return np.select([np.asarray(soh) >= 0.90, np.asarray(soh) >= 0.80], [0, 1], default=2)

def classification_metrics(y_true, y_pred, labels=(0, 1, 2)):
    out = {"Accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        out[f"Precision_{avg}"] = precision_score(y_true, y_pred, average=avg, labels=list(labels), zero_division=0)
        out[f"Recall_{avg}"]    = recall_score(y_true, y_pred, average=avg, labels=list(labels), zero_division=0)
        out[f"F1_{avg}"]        = f1_score(y_true, y_pred, average=avg, labels=list(labels), zero_division=0)
    return out

def confusion(y_true, y_pred, labels=(0, 1, 2), names=("Healthy", "Degraded", "End-of-life")):
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    return pd.DataFrame(cm, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names])

def per_class_report(y_true, y_pred, names=("Healthy", "Degraded", "End-of-life")):
    return pd.DataFrame(classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=list(names),
                                              output_dict=True, zero_division=0)).T

def plot_confusion(y_true, y_pred, ax=None, normalize="true", title=None):
    return ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=[0, 1, 2],
        display_labels=["Healthy", "Degraded", "EOL"], normalize=normalize, cmap="Blues", ax=ax, colorbar=False).ax_.set_title(title or "")

# ---------------- K-fold cross-validation ----------------
def cross_validate(df, feats, make_model, task="reg", groups_col="cell", grouped=True, k=None, seed=0):
    """grouped=True: K-fold where no cell is in both train and test (K = number of cells by default).
       grouped=False: ordinary shuffled K-fold (K=5) - leaky, use only as a comparison."""
    y = df["soh"].values if task == "reg" else health_class(df["soh"].values)
    splitter = GroupKFold(k or df[groups_col].nunique()).split(df, groups=df[groups_col]) if grouped \
               else KFold(k or 5, shuffle=True, random_state=seed).split(df)
    rows, oof = [], []
    for fold, (tr, te) in enumerate(splitter):
        m = make_model().fit(df.iloc[tr][feats], y[tr]); p = m.predict(df.iloc[te][feats])
        res = regression_metrics(y[te], p) if task == "reg" else classification_metrics(y[te], p)
        rows.append({"fold": fold, "n_test": len(te), **res})
        oof.append(pd.DataFrame({"cell": df.iloc[te][groups_col].values, "y": y[te], "p": p}))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)

# ---------------- Bootstrap confidence intervals ----------------
def bootstrap_ci(oof, metric_fn, n_boot=1000, by="cell", alpha=0.05, seed=0):
    """oof: DataFrame with columns cell, y, p. by='cell' resamples whole cells (honest for correlated cycles);
       by='cycle' resamples individual rows (narrower, optimistic). metric_fn(y_true, y_pred) -> float."""
    rng = np.random.default_rng(seed); y, p = oof["y"].values, oof["p"].values
    cells = oof["cell"].unique(); idx = {c: np.where(oof["cell"].values == c)[0] for c in cells}
    vals = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[c] for c in rng.choice(cells, len(cells), replace=True)]) if by == "cell" \
             else rng.integers(0, len(y), len(y))
        vals.append(metric_fn(y[ii], p[ii]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return metric_fn(y, p), lo, hi
