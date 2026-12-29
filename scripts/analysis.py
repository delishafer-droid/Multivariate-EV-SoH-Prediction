import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score, f1_score, confusion_matrix,
                             mean_absolute_error, precision_recall_fscore_support, ConfusionMatrixDisplay)
from models import *
rng = np.random.default_rng(SEED)
rmse = lambda y, p: mean_squared_error(y, p) ** 0.5
mf1 = lambda y, p: f1_score(y, p, average="macro", zero_division=0)
METRICS = {"reg": {"RMSE": rmse, "R2": r2_score}, "clf": {"Accuracy": accuracy_score, "Macro-F1": mf1}}
OUT = []

# ---------- 1. bootstrap CIs (pooled out-of-fold predictions, grouped K-fold, primary features) ----------
def boot(g, fns, by, n=1000):
    cells = g.cell.unique(); idx_by = {c: np.where(g.cell.values == c)[0] for c in cells}
    y, p = g.y.values, g.p.values; res = {k: [] for k in fns}
    for _ in range(n):
        if by == "cell":
            ii = np.concatenate([idx_by[c] for c in rng.choice(cells, len(cells), replace=True)])
        else:
            ii = rng.integers(0, len(y), len(y))
        for k, f in fns.items(): res[k].append(f(y[ii], p[ii]))
    return {k: (f(y, p), *np.percentile(v, [2.5, 97.5])) for (k, f), v in zip(fns.items(), res.values())}

rows = []
for ds in ["nasa", "calce"]:
    O = pd.read_pickle(f"results/{ds}_oof.pkl")
    O = O[(O.features == "primary") & (O.split == "grouped_kfold")]
    for (task, model), g in O.groupby(["task", "model"]):
        for by in ["cell", "cycle"]:
            for k, (est, lo, hi) in boot(g, METRICS[task], by, n=500 if by == "cell" else 300).items():
                rows.append(dict(dataset=ds, task=task, model=model, metric=k, bootstrap=by, estimate=est, ci_low=lo, ci_high=hi))
B = pd.DataFrame(rows); B.to_csv("results/bootstrap_ci.csv", index=False)
print(B[B.bootstrap == "cell"].pivot_table(index=["dataset", "task", "model"], columns="metric", values=["estimate", "ci_low", "ci_high"]).round(3).to_string())

# ---------- 2. confusion matrices (pooled grouped K-fold) ----------
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, ds in zip(ax, ["nasa", "calce"]):
    O = pd.read_pickle(f"results/{ds}_oof.pkl"); g = O[(O.features == "primary") & (O.split == "grouped_kfold") & (O.task == "clf") & (O.model == "Random Forest")]
    cm = confusion_matrix(g.y, g.p, labels=[0, 1, 2]); pd.DataFrame(cm, index=["true_healthy", "true_degraded", "true_EOL"], columns=["pred_healthy", "pred_degraded", "pred_EOL"]).to_csv(f"results/{ds}_confusion_rf.csv")
    ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Degraded", "EOL"]).plot(ax=a, colorbar=False, cmap="Blues"); a.set_title(f"{ds.upper()} - Random Forest (leave-one-cell-out)", fontsize=9)
plt.tight_layout(); plt.savefig("results/figures/fig_confusion.png", dpi=150); plt.close()

# ---------- 3. predicted vs true for one held-out cell (best regressor per dataset) ----------
R = {ds: pd.read_csv(f"results/{ds}_reg_folds.csv") for ds in ["nasa", "calce"]}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, ds, cell in zip(ax, ["nasa", "calce"], ["B0005", "CS2_35"]):
    r = R[ds]; best = r[(r.features == "primary") & (r.split == "grouped_kfold")].groupby("model").rmse.mean().idxmin()
    O = pd.read_pickle(f"results/{ds}_oof.pkl"); g = O[(O.features == "primary") & (O.split == "grouped_kfold") & (O.task == "reg") & (O.model == best) & (O.cell == cell)]
    a.plot(g.y.values, label="true SoH"); a.plot(g.p.values, label=f"predicted ({best})", alpha=.85); a.set_title(f"{ds.upper()} held-out cell {cell}"); a.set_xlabel("cycle index"); a.set_ylabel("SoH"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/figures/fig_pred_vs_true.png", dpi=150); plt.close()

# ---------- 4. leakage figure: shuffled vs grouped K-fold ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, ds in zip(ax, ["nasa", "calce"]):
    t = R[ds][R[ds].features == "primary"].groupby(["model", "split"]).rmse.mean().unstack()[["shuffled_kfold", "grouped_kfold"]]
    t.plot.bar(ax=a, rot=25); a.set_title(f"{ds.upper()}: RMSE by validation scheme"); a.set_ylabel("RMSE (SoH fraction)"); a.legend(["shuffled K-fold (leaky)", "grouped by cell"], fontsize=8)
plt.tight_layout(); plt.savefig("results/figures/fig_leakage.png", dpi=150); plt.close()

# ---------- 5. cross-dataset (shared relative features) ----------
D = {ds: pd.read_csv(f"data/processed/{ds}.csv").dropna(subset=SHARED).reset_index(drop=True) for ds in ["nasa", "calce"]}
rows = []
for src, tgt in [("nasa", "calce"), ("calce", "nasa")]:
    tr, te = D[src], D[tgt]
    for name, mk in REG.items():
        p = mk().fit(tr[SHARED], tr.soh).predict(te[SHARED])
        rows.append(dict(direction=f"{src}->{tgt}", task="reg", model=name, rmse=rmse(te.soh, p), mae=mean_absolute_error(te.soh, p), r2=r2_score(te.soh, p)))
    for name, mk in CLF.items():
        p = mk().fit(tr[SHARED], health_class(tr.soh.values)).predict(te[SHARED]); c = health_class(te.soh.values)
        pr, rc, f1, _ = precision_recall_fscore_support(c, p, average="macro", zero_division=0)
        rows.append(dict(direction=f"{src}->{tgt}", task="clf", model=name, accuracy=accuracy_score(c, p), precision=pr, recall=rc, f1=f1))
X = pd.DataFrame(rows); X.to_csv("results/cross_dataset.csv", index=False)
print(X[X.task == "reg"].round(3).to_string()); print(X[X.task == "clf"].round(3).to_string())
