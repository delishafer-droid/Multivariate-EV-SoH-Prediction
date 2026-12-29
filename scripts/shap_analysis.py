import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, shap, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
from models import *
names = {"v_mean":"Mean discharge voltage","v_std":"Discharge voltage std","i_mean":"Mean discharge current","t_mean":"Mean temperature","t_max":"Max temperature",
 "t_rise":"Temperature rise","chg_cc":"Charge CC time","chg_cv":"Charge CV time","chg_time":"Total charge time","re":"Electrolyte resistance (Re)","rct":"Charge-transfer resistance (Rct)","ir":"Internal resistance","cycle":"Cycle number"}
fig, ax = plt.subplots(1, 2, figsize=(13, 5)); tabs = []
for a, ds in zip(ax, ["nasa", "calce"]):
    feats = feature_sets(ds)["primary"]; df = pd.read_csv(f"data/processed/{ds}.csv").dropna(subset=feats).reset_index(drop=True)
    sv, Xs = [], []
    for tr, te in GroupKFold(df.cell.nunique()).split(df, groups=df.cell):
        m = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED, n_jobs=1).fit(df.iloc[tr][feats], df.soh.values[tr])
        sv.append(shap.TreeExplainer(m).shap_values(df.iloc[te][feats])); Xs.append(df.iloc[te][feats])
    sv, X = np.vstack(sv), pd.concat(Xs)
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(); imp.index = [names[i] for i in imp.index]
    tabs.append(imp.sort_values(ascending=False).rename(ds)); imp.plot.barh(ax=a, color="#3b6ea5"); a.set_title(f"{ds.upper()}: mean |SHAP| (XGBoost, held-out cells)"); a.set_xlabel("mean |SHAP value| (SoH units)")
    shap.summary_plot(sv, X.rename(columns=names), show=False, plot_size=(7, 5)); plt.title(f"{ds.upper()} SHAP summary"); plt.tight_layout(); plt.savefig(f"results/figures/fig_shap_{ds}_beeswarm.png", dpi=150); plt.close()
    fig_ = plt.figure
plt.figure(fig.number); plt.tight_layout(); fig.savefig("results/figures/fig_shap_importance.png", dpi=150)
pd.concat(tabs, axis=1).round(4).to_csv("results/shap_importance.csv"); print(pd.concat(tabs, axis=1).round(4))
