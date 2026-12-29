"""
review3.py - ALL Review 3 code in one file.

Review 3 topics covered
  1. Dimensionality reduction : PCA (scree plot, loadings, projections) + PCA as a front-end for classifiers
  2. Classification           : KNN, Gaussian / Multinomial / Bernoulli Naive Bayes, SVM with linear / poly / RBF / sigmoid kernels
  3. Clustering + evaluation  : K-Means, hierarchical (Ward), elbow, silhouette, Davies-Bouldin, Calinski-Harabasz, ARI / NMI, dendrogram
  4. Trees and neural nets    : Decision Tree (Gini vs entropy), Random Forest, ANN (MLP), Perceptron learning

Validation: grouped K-fold with K = number of cells (= leave-one-cell-out). Scalers / PCA are fitted inside the training fold only.

Run from the project folder (needs data/processed/nasa.csv and calce.csv):
    python scripts/review3.py            # everything (about 6-8 minutes)
    python scripts/review3.py clf        # 1. classifier + regression results  -> results/r3_*_folds.csv
    python scripts/review3.py unsup      # 2. PCA + clustering + figures
    python scripts/review3.py figs       # 3. comparison, tree, KNN, perceptron/ANN figures  (needs 'clf' first)
    python scripts/review3.py tables     # 4. results/RESULTS_R3_SUMMARY.md                  (needs the other three first)
"""
import sys, os, warnings, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore"); plt.rcParams.update({"font.size": 9})

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Perceptron
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score)

SEED, DS = 0, ["nasa", "calce"]
S = StandardScaler
T = {"nasa": "NASA PCoE", "calce": "CALCE CS2"}
FEATURES = {"nasa":  ["v_mean", "v_std", "i_mean", "t_mean", "t_max", "t_rise", "chg_cc", "chg_cv", "chg_time", "re", "rct", "cycle"],
            "calce": ["v_mean", "v_std", "i_mean", "chg_cc", "chg_cv", "chg_time", "ir", "cycle"]}
NAMES = {"v_mean": "mean disch. voltage", "v_std": "disch. voltage std", "i_mean": "mean disch. current", "t_mean": "mean temp.", "t_max": "max temp.",
         "t_rise": "temp. rise", "chg_cc": "charge CC time", "chg_cv": "charge CV time", "chg_time": "total charge time", "re": "Re", "rct": "Rct",
         "ir": "internal resistance", "cycle": "cycle number"}

def health_class(soh):          # 0 healthy (>=0.90), 1 degraded (0.80-0.90), 2 end-of-life (<0.80)
    return np.select([np.asarray(soh) >= 0.90, np.asarray(soh) >= 0.80], [0, 1], default=2)

def load(ds, with_cycle=True):
    f = FEATURES[ds] if with_cycle else [x for x in FEATURES[ds] if x != "cycle"]
    return pd.read_csv(f"data/processed/{ds}.csv").dropna(subset=f).reset_index(drop=True), f

# ======================================================================================================================
# MODELS
# ======================================================================================================================
CLF3 = {
    "KNN (k=5)":               lambda: make_pipeline(S(), KNeighborsClassifier(5)),
    "Gaussian NB":             lambda: make_pipeline(S(), GaussianNB()),
    "Multinomial NB":          lambda: make_pipeline(MinMaxScaler(clip=True), MultinomialNB()),     # needs non-negative inputs
    "Bernoulli NB":            lambda: make_pipeline(S(), BernoulliNB(binarize=0.0)),              # binarised at the training mean
    "SVM linear":              lambda: make_pipeline(S(), SVC(kernel="linear", C=1, class_weight="balanced")),
    "SVM poly (deg 3)":        lambda: make_pipeline(S(), SVC(kernel="poly", degree=3, C=1, class_weight="balanced")),
    "SVM RBF":                 lambda: make_pipeline(S(), SVC(kernel="rbf", C=1, class_weight="balanced")),
    "SVM sigmoid":             lambda: make_pipeline(S(), SVC(kernel="sigmoid", C=1, class_weight="balanced")),
    "Decision Tree (Gini)":    lambda: DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    "Decision Tree (Entropy)": lambda: DecisionTreeClassifier(criterion="entropy", max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    "Random Forest (Gini)":    lambda: RandomForestClassifier(200, criterion="gini", min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1),
    "Random Forest (Entropy)": lambda: RandomForestClassifier(200, criterion="entropy", min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1),
    "Perceptron":              lambda: make_pipeline(S(), Perceptron(max_iter=1000, tol=1e-3, class_weight="balanced", random_state=SEED)),
    "ANN (MLP 32-16)":         lambda: make_pipeline(S(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000, random_state=SEED)),
    "PCA + KNN":               lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), KNeighborsClassifier(5)),
    "PCA + SVM RBF":           lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), SVC(kernel="rbf", C=1, class_weight="balanced")),
    "PCA + Random Forest":     lambda: make_pipeline(S(), PCA(0.95, random_state=SEED),
                                                     RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1)),
}
REG3 = {   # the same ideas applied to the regression target (SoH)
    "KNN regressor (k=5)":       lambda: make_pipeline(S(), KNeighborsRegressor(5)),
    "Decision Tree regressor":   lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=SEED),
    "ANN regressor (MLP 32-16)": lambda: TransformedTargetRegressor(     # the target is scaled, otherwise the MLP underfits
        regressor=make_pipeline(S(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000, random_state=SEED)), transformer=StandardScaler()),
    "PCA + Linear Regression":   lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), LinearRegression()),
}

def cv_scores(df, f, make):      # grouped K-fold: mean accuracy and macro-F1 over held-out cells
    c = health_class(df.soh.values); a, m = [], []
    for tr, te in GroupKFold(df.cell.nunique()).split(df, groups=df.cell):
        p = make().fit(df.iloc[tr][f], c[tr]).predict(df.iloc[te][f])
        a.append(accuracy_score(c[te], p)); m.append(f1_score(c[te], p, average="macro", zero_division=0))
    return np.mean(a), np.mean(m)

# ======================================================================================================================
# STAGE 1: classification + regression results (leave-one-cell-out)
# ======================================================================================================================
def stage_clf():
    for ds in DS:
        df, f = load(ds); y, c = df.soh.values, health_class(df.soh.values); rows, rrows = [], []
        for tr, te in GroupKFold(df.cell.nunique()).split(df, groups=df.cell):
            cell = df.iloc[te].cell.iloc[0]; Xtr, Xte = df.iloc[tr][f], df.iloc[te][f]
            for name, mk in CLF3.items():
                p = mk().fit(Xtr, c[tr]).predict(Xte); pr, rc, f1, _ = precision_recall_fscore_support(c[te], p, average="macro", zero_division=0)
                rows.append(dict(dataset=ds, fold=cell, model=name, accuracy=accuracy_score(c[te], p), precision=pr, recall=rc, f1=f1))
            for name, mk in REG3.items():
                p = mk().fit(Xtr, y[tr]).predict(Xte); mse = mean_squared_error(y[te], p)
                rrows.append(dict(dataset=ds, fold=cell, model=name, mae=mean_absolute_error(y[te], p), mse=mse, rmse=mse ** 0.5, r2=r2_score(y[te], p)))
            print(ds, "held-out cell", cell, "done", flush=True)
        pd.DataFrame(rows).to_csv(f"results/r3_{ds}_clf_folds.csv", index=False); pd.DataFrame(rrows).to_csv(f"results/r3_{ds}_reg_folds.csv", index=False)
        print(pd.DataFrame(rows).groupby("model")[["accuracy", "precision", "recall", "f1"]].mean().sort_values("f1", ascending=False).round(3))

# ======================================================================================================================
# STAGE 2: PCA and clustering (unsupervised; standardised operating features, cycle number excluded)
# ======================================================================================================================
def stage_unsup():
    D, F, X = {}, {}, {}
    for ds in DS: D[ds], F[ds] = load(ds, with_cycle=False); X[ds] = S().fit_transform(D[ds][F[ds]])
    # ---- PCA ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); fig2, ax2 = plt.subplots(2, 3, figsize=(13, 7.5)); ev_rows, load_rows = [], []
    for j, ds in enumerate(DS):
        p = PCA().fit(X[ds]); ev = p.explained_variance_ratio_; cum = np.cumsum(ev); n = range(1, len(ev) + 1)
        ax[j].bar(n, ev, label="per component"); ax[j].plot(n, cum, "ro-", label="cumulative"); ax[j].axhline(.95, c="k", ls=":", lw=.8)
        ax[j].set_title(f"{T[ds]}: PCA scree plot"); ax[j].set_xlabel("principal component"); ax[j].set_ylabel("explained variance ratio"); ax[j].legend(fontsize=8)
        ev_rows += [dict(dataset=ds, PC=i + 1, explained_variance=e, cumulative=c_) for i, (e, c_) in enumerate(zip(ev, cum))]
        L = pd.DataFrame(p.components_[:3].T, index=[NAMES[x] for x in F[ds]], columns=["PC1", "PC2", "PC3"]); L["dataset"] = ds; load_rows.append(L)
        Z, df = p.transform(X[ds]), D[ds]; cls = health_class(df.soh.values)
        s = ax2[j, 0].scatter(Z[:, 0], Z[:, 1], c=df.soh, cmap="viridis", s=5); plt.colorbar(s, ax=ax2[j, 0], label="SoH"); ax2[j, 0].set_title(f"{T[ds]}: coloured by SoH")
        for k, (lab, col) in enumerate(zip(["Healthy", "Degraded", "EOL"], ["#2a9d8f", "#e9c46a", "#e76f51"])): ax2[j, 1].scatter(Z[cls == k, 0], Z[cls == k, 1], s=5, c=col, label=lab)
        ax2[j, 1].legend(fontsize=7, markerscale=2); ax2[j, 1].set_title(f"{T[ds]}: coloured by health class")
        for cell in df.cell.unique(): m = (df.cell == cell).values; ax2[j, 2].scatter(Z[m, 0], Z[m, 1], s=4, label=cell)
        ax2[j, 2].legend(fontsize=6, markerscale=2); ax2[j, 2].set_title(f"{T[ds]}: coloured by cell")
        for a in ax2[j]: a.set_xlabel(f"PC1 ({ev[0]*100:.0f}%)"); a.set_ylabel(f"PC2 ({ev[1]*100:.0f}%)")
    fig.tight_layout(); fig.savefig("results/figures/fig_r3_pca_scree.png", dpi=150); fig2.tight_layout(); fig2.savefig("results/figures/fig_r3_pca_projection.png", dpi=150); plt.close("all")
    pd.DataFrame(ev_rows).to_csv("results/r3_pca_variance.csv", index=False); pd.concat(load_rows).round(3).to_csv("results/r3_pca_loadings.csv")
    # ---- clustering: internal metrics for k = 2..8 and external comparison at k = 3 ----
    rows, ext = [], []; fig, ax = plt.subplots(2, 4, figsize=(15, 6.5))
    for j, ds in enumerate(DS):
        Zl = linkage(X[ds], "ward")
        for k in range(2, 9):
            km = KMeans(k, n_init=10, random_state=SEED).fit(X[ds])
            for meth, lab in [("K-Means", km.labels_), ("Hierarchical (Ward)", fcluster(Zl, k, "maxclust"))]:
                rows.append(dict(dataset=ds, method=meth, k=k, inertia=km.inertia_ if meth == "K-Means" else np.nan, silhouette=silhouette_score(X[ds], lab),
                                 davies_bouldin=davies_bouldin_score(X[ds], lab), calinski_harabasz=calinski_harabasz_score(X[ds], lab)))
        R = pd.DataFrame([r for r in rows if r["dataset"] == ds])
        for i, (m, t) in enumerate([("inertia", "Elbow (K-Means inertia)"), ("silhouette", "Silhouette (higher = better)"),
                                    ("davies_bouldin", "Davies-Bouldin (lower = better)"), ("calinski_harabasz", "Calinski-Harabasz (higher = better)")]):
            for meth, g in R.groupby("method"):
                if m == "inertia" and meth != "K-Means": continue
                ax[j, i].plot(g.k, g[m], "o-", label=meth)
            ax[j, i].set_title(f"{T[ds]}: {t}", fontsize=8); ax[j, i].set_xlabel("k"); ax[j, i].legend(fontsize=7)
        cls, cell = health_class(D[ds].soh.values), D[ds].cell.values
        for meth, lab in [("K-Means", KMeans(3, n_init=10, random_state=SEED).fit_predict(X[ds])), ("Hierarchical (Ward)", fcluster(Zl, 3, "maxclust"))]:
            purity = lambda truth: sum(pd.Series(truth[lab == c_]).value_counts().iloc[0] for c_ in np.unique(lab)) / len(lab)
            ext.append(dict(dataset=ds, method=meth, k=3, ARI_vs_health_class=adjusted_rand_score(cls, lab), NMI_vs_health_class=normalized_mutual_info_score(cls, lab),
                            purity_vs_health_class=purity(cls), ARI_vs_cell=adjusted_rand_score(cell, lab), NMI_vs_cell=normalized_mutual_info_score(cell, lab), purity_vs_cell=purity(cell)))
            print(ds, meth, "k=3 cluster profile (mean SoH per cluster):"); print(D[ds].assign(cluster=lab).groupby("cluster").soh.agg(["size", "mean", "min", "max"]).round(3))
    fig.tight_layout(); fig.savefig("results/figures/fig_r3_cluster_metrics.png", dpi=150); plt.close()
    pd.DataFrame(rows).round(4).to_csv("results/r3_cluster_metrics.csv", index=False); E = pd.DataFrame(ext); E.round(3).to_csv("results/r3_cluster_external.csv", index=False); print(E.round(3).to_string())
    # ---- clusters on the PCA plane + dendrogram ----
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    for j, ds in enumerate(DS):
        pz = PCA(2).fit_transform(X[ds]); Zl = linkage(X[ds], "ward")
        for i, (t, lab) in enumerate([("K-Means (k=3)", KMeans(3, n_init=10, random_state=SEED).fit_predict(X[ds])), ("Hierarchical Ward (k=3)", fcluster(Zl, 3, "maxclust"))]):
            ax[j, i].scatter(pz[:, 0], pz[:, 1], c=lab, cmap="Set2", s=5); ax[j, i].set_title(f"{T[ds]}: {t}"); ax[j, i].set_xlabel("PC1"); ax[j, i].set_ylabel("PC2")
        dendrogram(Zl, truncate_mode="lastp", p=25, ax=ax[j, 2], no_labels=True); ax[j, 2].set_title(f"{T[ds]}: Ward dendrogram (last 25 merges)"); ax[j, 2].set_ylabel("distance")
    fig.tight_layout(); fig.savefig("results/figures/fig_r3_clusters_dendrogram.png", dpi=150); plt.close()

# ======================================================================================================================
# STAGE 3: comparison, decision tree, KNN, perceptron / ANN figures
# ======================================================================================================================
def stage_figs():
    D = {ds: load(ds) for ds in DS}
    # 1. all classifiers
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a, ds in zip(ax, DS):
        C = pd.read_csv(f"results/r3_{ds}_clf_folds.csv").groupby("model")[["accuracy", "f1"]].mean().sort_values("f1")
        C.plot.barh(ax=a, width=.8); a.set_xlim(0, 1); a.set_title(f"{T[ds]}: classifiers (leave-one-cell-out)"); a.legend(["accuracy", "macro-F1"], fontsize=8, loc="lower right"); a.set_ylabel("")
    plt.tight_layout(); plt.savefig("results/figures/fig_r3_classifier_comparison.png", dpi=150); plt.close()
    # 2. decision tree: depth sweep, Gini vs entropy
    rows = []
    for ds in DS:
        df, f = D[ds]
        for crit in ["gini", "entropy"]:
            for d in [2, 3, 4, 5, 6, 8, 10, 15, None]:
                acc, m = cv_scores(df, f, lambda: DecisionTreeClassifier(criterion=crit, max_depth=d, min_samples_leaf=5, class_weight="balanced", random_state=SEED))
                rows.append(dict(dataset=ds, criterion=crit, max_depth=d if d else 99, accuracy=acc, macro_f1=m))
    Tr = pd.DataFrame(rows); Tr.round(4).to_csv("results/r3_tree_depth_criterion.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, ds in zip(ax, DS):
        for crit, g in Tr[Tr.dataset == ds].groupby("criterion"): a.plot(g.max_depth.astype(str).replace("99", "None"), g.macro_f1, "o-", label=crit)
        a.set_title(f"{T[ds]}: decision tree macro-F1 vs depth"); a.set_xlabel("max depth"); a.set_ylabel("macro-F1 (leave-one-cell-out)"); a.legend()
    plt.tight_layout(); plt.savefig("results/figures/fig_r3_tree_depth.png", dpi=150); plt.close()
    # 3. interpretable depth-3 tree (fitted on all cells - illustration only)
    fig, ax = plt.subplots(2, 1, figsize=(15, 11))
    for a, ds in zip(ax, DS):
        df, f = D[ds]; t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=SEED).fit(df[f], health_class(df.soh.values))
        plot_tree(t, feature_names=[NAMES[x] for x in f], class_names=["Healthy", "Degraded", "EOL"], filled=True, rounded=True, fontsize=7, ax=a)
        a.set_title(f"{T[ds]}: depth-3 decision tree (Gini), fitted on all cells - for illustration")
    plt.tight_layout(); plt.savefig("results/figures/fig_r3_decision_tree.png", dpi=130); plt.close()
    # 4. KNN: effect of k
    rows = []
    for ds in DS:
        df, f = D[ds]
        for k in [1, 3, 5, 7, 11, 15, 21, 31]:
            acc, m = cv_scores(df, f, lambda: make_pipeline(S(), KNeighborsClassifier(k))); rows.append(dict(dataset=ds, k=k, accuracy=acc, macro_f1=m))
    K = pd.DataFrame(rows); K.round(4).to_csv("results/r3_knn_k.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, ds in zip(ax, DS):
        g = K[K.dataset == ds]; a.plot(g.k, g.accuracy, "o-", label="accuracy"); a.plot(g.k, g.macro_f1, "s-", label="macro-F1"); a.set_title(f"{T[ds]}: KNN vs k"); a.set_xlabel("k"); a.legend()
    plt.tight_layout(); plt.savefig("results/figures/fig_r3_knn_k.png", dpi=150); plt.close()
    # 5. perceptron learning curve and MLP loss curve (trained on all cells)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); rng = np.random.default_rng(SEED)
    for ds, col in zip(DS, ["C0", "C1"]):
        df, f = D[ds]; X = S().fit_transform(df[f]); y = health_class(df.soh.values)
        p = Perceptron(eta0=1.0, random_state=SEED); acc = []
        for ep in range(60):
            idx = rng.permutation(len(y)); p.partial_fit(X[idx], y[idx], classes=[0, 1, 2]); acc.append(accuracy_score(y, p.predict(X)))
        ax[0].plot(range(1, 61), acc, label=T[ds], c=col)
        ax[1].plot(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000, random_state=SEED).fit(X, y).loss_curve_, label=T[ds], c=col)
    ax[0].set_title("Perceptron learning: training accuracy per epoch"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training accuracy"); ax[0].legend()
    ax[1].set_title("ANN (MLP 32-16): training loss"); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("cross-entropy loss"); ax[1].legend()
    plt.tight_layout(); plt.savefig("results/figures/fig_r3_perceptron_ann.png", dpi=150); plt.close()
    # 6. Gini feature importance of the random forest
    imp = {}
    for ds in DS:
        df, f = D[ds]; rf = RandomForestClassifier(300, class_weight="balanced", random_state=SEED, n_jobs=1).fit(df[f], health_class(df.soh.values))
        imp[ds] = pd.Series(rf.feature_importances_, index=[NAMES[x] for x in f]).sort_values(ascending=False)
    I = pd.concat(imp, axis=1); I.round(4).to_csv("results/r3_rf_gini_importance.csv"); print(I.round(3))

# ======================================================================================================================
# STAGE 4: summary tables (needs `pip install tabulate`)
# ======================================================================================================================
def stage_tables():
    ms = lambda s: f"{s.mean():.3f} ± {s.std():.3f}"
    L = ["# Review 3 results summary (auto-generated)\n", "Leave-one-cell-out; mean ± std over held-out cells. Classes: healthy >=0.90, degraded 0.80-0.90, EOL <0.80; macro-averaged. Untuned hyperparameters.\n"]
    for ds in DS:
        C, R = pd.read_csv(f"results/r3_{ds}_clf_folds.csv"), pd.read_csv(f"results/r3_{ds}_reg_folds.csv")
        L += [f"## {ds.upper()} - classification\n", "| Model | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|"]
        for m in C.groupby("model").f1.mean().sort_values(ascending=False).index:
            g = C[C.model == m]; L.append(f"| {m} | {ms(g.accuracy)} | {ms(g.precision)} | {ms(g.recall)} | {ms(g.f1)} |")
        L += ["", f"## {ds.upper()} - regression (SoH)\n", "| Model | MAE | RMSE | R² |", "|---|---|---|---|"]
        L += [f"| {m} | {g.mae.mean():.4f} | {g.rmse.mean():.4f} | {g.r2.mean():.3f} |" for m, g in R.groupby("model")] + [""]
    V = pd.read_csv("results/r3_pca_variance.csv")
    L += ["## PCA - cumulative explained variance\n", V.pivot(index="PC", columns="dataset", values="cumulative").round(3).to_markdown(), "",
          "## PCA - loadings\n", pd.read_csv("results/r3_pca_loadings.csv", index_col=0).to_markdown(), "",
          "## Cluster evaluation (internal)\n", pd.read_csv("results/r3_cluster_metrics.csv").round(3).to_markdown(index=False), "",
          "## Cluster evaluation (external, k = 3)\n", pd.read_csv("results/r3_cluster_external.csv").to_markdown(index=False), "",
          "## Decision tree: Gini vs entropy (macro-F1)\n", pd.read_csv("results/r3_tree_depth_criterion.csv").pivot_table(index=["dataset", "max_depth"], columns="criterion", values="macro_f1").round(3).to_markdown(), "",
          "## KNN: macro-F1 by k\n", pd.read_csv("results/r3_knn_k.csv").pivot(index="k", columns="dataset", values="macro_f1").round(3).to_markdown(), "",
          "## Random forest (Gini) importance\n", pd.read_csv("results/r3_rf_gini_importance.csv", index_col=0).to_markdown()]
    open("results/RESULTS_R3_SUMMARY.md", "w").write("\n".join(L)); print("wrote results/RESULTS_R3_SUMMARY.md")

if __name__ == "__main__":
    os.makedirs("results/figures", exist_ok=True)
    stages = {"clf": stage_clf, "unsup": stage_unsup, "figs": stage_figs, "tables": stage_tables}
    todo = sys.argv[1:] or list(stages)
    for name in todo:
        t = time.time(); print(f"\n##### stage: {name}", flush=True); stages[name](); print(f"##### {name} finished in {time.time() - t:.0f} s", flush=True)
