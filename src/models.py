import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
SEED = 0
def health_class(soh):            # 0 healthy (>=0.90), 1 degraded (0.80-0.90), 2 end-of-life (<0.80)
    return np.select([soh >= 0.90, soh >= 0.80], [0, 1], default=2)
REG = {
 "Linear Regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
 "Random Forest":     lambda: RandomForestRegressor(200, min_samples_leaf=2, random_state=SEED, n_jobs=1),
 "XGBoost":           lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED, n_jobs=1),
 "LightGBM":          lambda: LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05, random_state=SEED, verbose=-1, n_jobs=1),
 "SVR":               lambda: make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.01)),
}
CLF = {
 "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
 "Random Forest":       lambda: RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1),
 "XGBoost":             lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED, n_jobs=1),
 "LightGBM":            lambda: LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=1),
 "SVM":                 lambda: make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
}
FEATURES = {
 "nasa":  {"primary": ["v_mean","v_std","i_mean","t_mean","t_max","t_rise","chg_cc","chg_cv","chg_time","re","rct","cycle"],
           },
 "calce": {"primary": ["v_mean","v_std","i_mean","chg_cc","chg_cv","chg_time","ir","cycle"],
           },
}
def feature_sets(ds):
    p = FEATURES[ds]["primary"]
    return {"primary": p, "with_discharge_duration": p + ["dur"], "no_cycle_number": [f for f in p if f != "cycle"]}
SHARED = ["rel_v_mean","rel_v_std","rel_chg_cc","rel_chg_cv","rel_chg_time"]   # cross-dataset feature set
