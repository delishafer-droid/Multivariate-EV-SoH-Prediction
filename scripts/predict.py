"""Predict SoH and health class.  Usage: python predict.py nasa my_cycles.csv
CSV needs one row per cycle with the model's feature columns (names printed on error)."""
import sys, joblib, pandas as pd
ds, path = sys.argv[1], sys.argv[2]
m = joblib.load(f"models/{ds}_final.joblib"); X = pd.read_csv(path)
missing = [f for f in m["features"] if f not in X.columns]
if missing: sys.exit(f"Missing columns: {missing}\nRequired: {m['features']}")
out = X.copy()
out["pred_soh"] = m["reg"].predict(X[m["features"]])
out["pred_class"] = pd.Series(m["clf"].predict(X[m["features"]])).map({0: "healthy", 1: "degraded", 2: "end-of-life"}).values
print(out[["pred_soh", "pred_class"]].describe(include="all")); out.to_csv("predictions.csv", index=False); print("saved predictions.csv")
