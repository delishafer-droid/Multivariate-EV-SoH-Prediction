import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9})
DS = ["nasa", "calce"]; T = {"nasa": "NASA PCoE", "calce": "CALCE CS2"}
R = {d: pd.read_csv(f"results/{d}_reg_folds.csv") for d in DS}; C = {d: pd.read_csv(f"results/{d}_clf_folds.csv") for d in DS}
O = {d: pd.read_pickle(f"results/{d}_oof.pkl") for d in DS}
col = {"Linear Regression": "#8c8c8c", "Logistic Regression": "#8c8c8c", "Random Forest": "#2a9d8f", "XGBoost": "#e76f51", "LightGBM": "#e9c46a", "SVR": "#6a4c93", "SVM": "#6a4c93"}

# 1. regression model comparison (RMSE and R2, mean +/- std over held-out cells)
fig, ax = plt.subplots(2, 2, figsize=(10, 6.5))
for j, d in enumerate(DS):
    g = R[d][(R[d].features == "primary") & (R[d].split == "grouped_kfold")].groupby("model")
    for i, (m, lab) in enumerate([("rmse", "RMSE (lower is better)"), ("r2", "R² (higher is better)")]):
        mu, sd = g[m].mean().sort_values(ascending=(m == "rmse")), g[m].std()
        ax[i, j].bar(mu.index, mu.values, yerr=sd[mu.index].values, color=[col[k] for k in mu.index], capsize=3)
        ax[i, j].set_title(f"{T[d]} - {lab}"); ax[i, j].tick_params(axis="x", rotation=25)
plt.suptitle("Regression models (leave-one-cell-out, mean ± std over cells)"); plt.tight_layout(); plt.savefig("results/figures/fig_model_comparison_regression.png", dpi=150); plt.close()

# 2. classification model comparison
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, d in zip(ax, DS):
    g = C[d][C[d].split == "grouped_kfold"].groupby("model")[["accuracy", "precision", "recall", "f1"]].mean().sort_values("accuracy", ascending=False)
    g.plot.bar(ax=a, rot=25, width=.8); a.set_ylim(0, 1); a.set_title(f"{T[d]} - classification (macro avg.)"); a.legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig("results/figures/fig_model_comparison_classification.png", dpi=150); plt.close()

# 3. predicted vs true SoH scatter, all regressors, pooled held-out predictions
fig, ax = plt.subplots(2, 5, figsize=(15, 5.8), sharex=True, sharey=True)
for i, d in enumerate(DS):
    g = O[d][(O[d].features == "primary") & (O[d].split == "grouped_kfold") & (O[d].task == "reg")]
    for j, (m, x) in enumerate(g.groupby("model")):
        a = ax[i, j]; a.scatter(x.y, x.p, s=4, alpha=.35, color=col[m]); a.plot([.55, 1.05], [.55, 1.05], "k--", lw=.8)
        a.set_title(f"{T[d]}: {m}", fontsize=8); a.set_xlim(.55, 1.05); a.set_ylim(.4, 1.1)
        if j == 0: a.set_ylabel("predicted SoH")
        if i == 1: a.set_xlabel("true SoH")
plt.tight_layout(); plt.savefig("results/figures/fig_pred_vs_true_all_models.png", dpi=150); plt.close()

# 4. SoH trajectory of one held-out cell, all regressors
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, d, cell in zip(ax, DS, ["B0005", "CS2_35"]):
    g = O[d][(O[d].features == "primary") & (O[d].split == "grouped_kfold") & (O[d].task == "reg") & (O[d].cell == cell)]
    a.plot(g[g.model == "Random Forest"].y.values, "k", lw=2, label="true SoH")
    for m, x in g.groupby("model"): a.plot(x.p.values, color=col[m], lw=1, alpha=.85, label=m)
    a.set_title(f"{T[d]}: held-out cell {cell}"); a.set_xlabel("cycle index"); a.set_ylabel("SoH"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/figures/fig_trajectory_all_models.png", dpi=150); plt.close()

# 5. residual distributions by model
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, d in zip(ax, DS):
    g = O[d][(O[d].features == "primary") & (O[d].split == "grouped_kfold") & (O[d].task == "reg")].copy(); g["res"] = g.p - g.y
    names = list(g.model.unique()); a.boxplot([g[g.model == m].res for m in names], labels=names, showfliers=False); a.axhline(0, c="k", lw=.8)
    a.set_title(f"{T[d]}: residuals (pred − true SoH)"); a.tick_params(axis="x", rotation=25)
plt.tight_layout(); plt.savefig("results/figures/fig_residuals.png", dpi=150); plt.close()
print("done")
