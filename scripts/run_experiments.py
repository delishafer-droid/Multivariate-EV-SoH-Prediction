import sys, time, pickle; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix)
from models import *

def rmse(y, p): return mean_squared_error(y, p) ** 0.5
def splits(kind, df):
    if kind == "grouped_kfold":   # K = number of cells  ->  leave-one-cell-out
        return GroupKFold(n_splits=df.cell.nunique()).split(df, groups=df.cell)
    return KFold(5, shuffle=True, random_state=SEED).split(df)     # shuffled K-fold (leaky comparison)

def run(df, ds, setname, feats, kinds, do_clf=True):
    reg_rows, clf_rows, oof = [], [], []
    y, c = df.soh.values, health_class(df.soh.values)
    for kind in kinds:
        for fold, (tr, te) in enumerate(splits(kind, df)):
            Xtr, Xte = df.iloc[tr][feats], df.iloc[te][feats]
            tag = df.iloc[te].cell.iloc[0] if kind == "grouped_kfold" else f"fold{fold}"
            for name, mk in REG.items():
                p = mk().fit(Xtr, y[tr]).predict(Xte)
                reg_rows.append(dict(dataset=ds, features=setname, split=kind, fold=tag, model=name, n=len(te),
                    mae=mean_absolute_error(y[te], p), mse=mean_squared_error(y[te], p), rmse=rmse(y[te], p), r2=r2_score(y[te], p)))
                oof.append(pd.DataFrame(dict(dataset=ds, features=setname, split=kind, task="reg", model=name, cell=df.iloc[te].cell.values, y=y[te], p=p)))
            if do_clf:
                if set(np.unique(c[tr])) != {0, 1, 2}: print("skip clf fold", kind, tag); continue
                for name, mk in CLF.items():
                    p = mk().fit(Xtr, c[tr]).predict(Xte)
                    pr, rc, f1, _ = precision_recall_fscore_support(c[te], p, average="macro", zero_division=0)
                    clf_rows.append(dict(dataset=ds, features=setname, split=kind, fold=tag, model=name, n=len(te),
                        accuracy=accuracy_score(c[te], p), precision=pr, recall=rc, f1=f1))
                    oof.append(pd.DataFrame(dict(dataset=ds, features=setname, split=kind, task="clf", model=name, cell=df.iloc[te].cell.values, y=c[te], p=p)))
    return pd.DataFrame(reg_rows), pd.DataFrame(clf_rows), pd.concat(oof, ignore_index=True)

if __name__ == "__main__":
    ds = sys.argv[1]; df = pd.read_csv(f"data/processed/{ds}.csv").dropna(subset=feature_sets(ds)["with_discharge_duration"]).reset_index(drop=True)
    print(ds, df.shape, "class counts per cell:"); print(pd.crosstab(df.cell, health_class(df.soh.values)))
    R, C, O = [], [], []
    for setname, feats in feature_sets(ds).items():
        t = time.time()
        kinds = ("grouped_kfold", "shuffled_kfold") if setname == "primary" else ("grouped_kfold",)
        r, c, o = run(df, ds, setname, feats, kinds, do_clf=(setname == "primary"))
        R.append(r); C.append(c); O.append(o); print(setname, "done", round(time.time() - t), "s", flush=True)
    pd.concat(R).to_csv(f"results/{ds}_reg_folds.csv", index=False)
    pd.concat(C).to_csv(f"results/{ds}_clf_folds.csv", index=False)
    pd.concat(O).to_pickle(f"results/{ds}_oof.pkl")
