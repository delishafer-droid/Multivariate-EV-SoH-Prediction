import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ms = lambda s: f"{s.mean():.4f} ± {s.std():.4f}"
ms3 = lambda s: f"{s.mean():.3f} ± {s.std():.3f}"
L = ["# Results summary (auto-generated from results/*.csv)\n",
     "All numbers: mean ± std over held-out cells (grouped K-fold with K = number of cells = leave-one-cell-out) unless stated. SoH in fractional units (0.01 = 1 percentage point). Models use fixed, untuned hyperparameters.\n"]
n = pd.read_csv("data/processed/nasa.csv"); c = pd.read_csv("data/processed/calce.csv")
L += ["## Table 1. Datasets\n", "| Dataset | Cells | Cycles used | Chemistry / format | Features available |", "|---|---|---|---|---|",
      f"| NASA PCoE | {n.cell.nunique()} (B0005, B0006, B0007, B0018) | {len(n)} | 18650 Li-ion, 2 Ah, 24 °C, 2 A discharge | voltage, current, temperature, charge CC/CV times, Re, Rct, cycle |",
      f"| CALCE CS2 | {c.cell.nunique()} (CS2_33-38) | {len(c)} (truncated at SoH < 0.70) | prismatic LCO, 1.1 Ah, 0.5C / 1C discharge | voltage, current, internal resistance, charge CC/CV times, cycle (no temperature) |\n"]
for ds in ["nasa", "calce"]:
    R = pd.read_csv(f"results/{ds}_reg_folds.csv"); C = pd.read_csv(f"results/{ds}_clf_folds.csv")
    g = R[(R.features == "primary") & (R.split == "grouped_kfold")]
    L += [f"## {ds.upper()} - regression (leave-one-cell-out, primary features)\n", "| Model | MAE | MSE | RMSE | R² |", "|---|---|---|---|---|"]
    for m, x in g.groupby("model"): L.append(f"| {m} | {ms(x.mae)} | {x.mse.mean():.5f} | {ms(x.rmse)} | {ms3(x.r2)} |")
    L += ["", f"## {ds.upper()} - classification (leave-one-cell-out; classes: healthy ≥0.90, degraded 0.80-0.90, EOL <0.80; macro-averaged)\n", "| Model | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for m, x in C[C.split == "grouped_kfold"].groupby("model"): L.append(f"| {m} | {ms3(x.accuracy)} | {ms3(x.precision)} | {ms3(x.recall)} | {ms3(x.f1)} |")
    L += ["", f"## {ds.upper()} - validation scheme comparison (RMSE and classification accuracy, mean over folds)\n", "| Model | RMSE shuffled K-fold | RMSE grouped by cell | Inflation (x) |", "|---|---|---|---|"]
    t = R[R.features == "primary"].groupby(["model", "split"]).rmse.mean().unstack()
    for m, row in t.iterrows(): L.append(f"| {m} | {row.shuffled_kfold:.4f} | {row.grouped_kfold:.4f} | {row.grouped_kfold/row.shuffled_kfold:.1f} |")
    ca = C.groupby(["model", "split"]).accuracy.mean().unstack()
    L += ["", "| Classifier | Accuracy shuffled K-fold | Accuracy grouped by cell |", "|---|---|---|"] + [f"| {m} | {r.shuffled_kfold:.3f} | {r.grouped_kfold:.3f} |" for m, r in ca.iterrows()]
    L += ["", f"## {ds.upper()} - feature ablation (RMSE, grouped by cell)\n", "| Model | primary | + discharge duration | − cycle number |", "|---|---|---|---|"]
    a = R[R.split == "grouped_kfold"].groupby(["model", "features"]).rmse.mean().unstack()
    L += [f"| {m} | {r.primary:.4f} | {r.with_discharge_duration:.4f} | {r.no_cycle_number:.4f} |" for m, r in a.iterrows()] + [""]
B = pd.read_csv("results/bootstrap_ci.csv"); B = B[B.bootstrap == "cell"]
L += ["## Bootstrap 95% CIs (resampling held-out cells, pooled out-of-fold predictions; 500 resamples)\n", "| Dataset | Task | Model | Metric | Estimate | 95% CI |", "|---|---|---|---|---|---|"]
L += [f"| {r.dataset} | {r.task} | {r.model} | {r.metric} | {r.estimate:.3f} | [{r.ci_low:.3f}, {r.ci_high:.3f}] |" for r in B.itertuples()]
X = pd.read_csv("results/cross_dataset.csv")
L += ["", "## Cross-dataset (shared relative features; single run)\n", "| Direction | Model | RMSE | R² |", "|---|---|---|---|"]
L += [f"| {r.direction} | {r.model} | {r.rmse:.3f} | {r.r2:.2f} |" for r in X[X.task == 'reg'].itertuples()]
L += ["", "| Direction | Classifier | Accuracy | Macro-F1 |", "|---|---|---|---|"] + [f"| {r.direction} | {r.model} | {r.accuracy:.3f} | {r.f1:.3f} |" for r in X[X.task == 'clf'].itertuples()]
L += ["", "## SHAP: mean |SHAP value| (XGBoost, held-out cells)\n", pd.read_csv("results/shap_importance.csv", index_col=0).to_markdown()]
open("results/RESULTS_SUMMARY.md", "w").write("\n".join(L))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (d, t) in zip(ax, [(n, "NASA PCoE"), (c, "CALCE CS2")]):
    for k, g in d.groupby("cell"): a.plot(g.cycle, g.soh, label=k, lw=1)
    a.axhline(0.8, c="k", ls=":", lw=.8); a.axhline(0.9, c="k", ls=":", lw=.8); a.set_title(t); a.set_xlabel("cycle"); a.set_ylabel("SoH"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/figures/fig_fade.png", dpi=150)
print("ok")
