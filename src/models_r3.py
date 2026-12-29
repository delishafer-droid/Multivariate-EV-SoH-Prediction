"""Review 3 models. Every pipeline does its own scaling inside the training fold (no leakage)."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import Perceptron
from sklearn.compose import TransformedTargetRegressor
SEED = 0
S = StandardScaler
CLF3 = {
 # --- K-nearest neighbours ---
 "KNN (k=5)":            lambda: make_pipeline(S(), KNeighborsClassifier(5)),
 # --- Naive Bayes ---
 "Gaussian NB":          lambda: make_pipeline(S(), GaussianNB()),
 "Multinomial NB":       lambda: make_pipeline(MinMaxScaler(clip=True), MultinomialNB()),   # needs non-negative inputs
 "Bernoulli NB":         lambda: make_pipeline(S(), BernoulliNB(binarize=0.0)),            # binarised at the training mean
 # --- SVM with different kernels ---
 "SVM linear":           lambda: make_pipeline(S(), SVC(kernel="linear", C=1, class_weight="balanced")),
 "SVM poly (deg 3)":     lambda: make_pipeline(S(), SVC(kernel="poly", degree=3, C=1, class_weight="balanced")),
 "SVM RBF":              lambda: make_pipeline(S(), SVC(kernel="rbf", C=1, class_weight="balanced")),
 "SVM sigmoid":          lambda: make_pipeline(S(), SVC(kernel="sigmoid", C=1, class_weight="balanced")),
 # --- Trees ---
 "Decision Tree (Gini)":    lambda: DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
 "Decision Tree (Entropy)": lambda: DecisionTreeClassifier(criterion="entropy", max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
 "Random Forest (Gini)":    lambda: RandomForestClassifier(200, criterion="gini", min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1),
 "Random Forest (Entropy)": lambda: RandomForestClassifier(200, criterion="entropy", min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1),
 # --- Neural models ---
 "Perceptron":           lambda: make_pipeline(S(), Perceptron(max_iter=1000, tol=1e-3, class_weight="balanced", random_state=SEED)),
 "ANN (MLP 32-16)":      lambda: make_pipeline(S(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000, random_state=SEED)),
 # --- PCA front-end (95% of variance kept) ---
 "PCA + KNN":            lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), KNeighborsClassifier(5)),
 "PCA + SVM RBF":        lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), SVC(kernel="rbf", C=1, class_weight="balanced")),
 "PCA + Random Forest":  lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1)),
}
REG3 = {
 "KNN regressor (k=5)":   lambda: make_pipeline(S(), KNeighborsRegressor(5)),
 "Decision Tree regressor": lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=SEED),
 "ANN regressor (MLP 32-16)": lambda: TransformedTargetRegressor(regressor=make_pipeline(S(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000, random_state=SEED)), transformer=StandardScaler()),
 "PCA + Linear Regression": lambda: make_pipeline(S(), PCA(0.95, random_state=SEED), __import__("sklearn.linear_model", fromlist=["LinearRegression"]).LinearRegression()),
}
