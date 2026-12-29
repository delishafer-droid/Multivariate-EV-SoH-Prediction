"""Train final models on ALL cells of one dataset and save them.  Usage: python train_final.py nasa|calce"""
import sys, joblib; sys.path.insert(0, "src")
import pandas as pd
from models import *
ds = sys.argv[1]
feats = feature_sets(ds)["primary"]
df = pd.read_csv(f"data/processed/{ds}.csv").dropna(subset=feats)
reg_name = {"nasa": "Linear Regression", "calce": "XGBoost"}[ds]      # best by leave-one-cell-out RMSE
reg = REG[reg_name]().fit(df[feats], df.soh)
clf = CLF["Random Forest"]().fit(df[feats], health_class(df.soh.values))
import os; os.makedirs("models", exist_ok=True)
joblib.dump(dict(reg=reg, clf=clf, features=feats, reg_name=reg_name), f"models/{ds}_final.joblib")
print(f"saved models/{ds}_final.joblib  (regressor: {reg_name}, classifier: Random Forest, features: {feats})")
