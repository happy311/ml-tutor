"""Extra cards. Each entry is a name, an explanation, a model and one setting to vary."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestClassifier as RFC, RandomForestRegressor as RFR,
    GradientBoostingClassifier as GBC, GradientBoostingRegressor as GBR, ExtraTreesClassifier as ETC,
    ExtraTreesRegressor as ETR, AdaBoostClassifier as ABC, AdaBoostRegressor as ABR)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier as KNC, KNeighborsRegressor as KNR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor as TTR
from .algorithms import REGISTRY, Algorithm
from .compare import LABS, chart, series, results

BOTH = ("classification", "regression")
# id: name, about, classifier, regressor, setting, values, fixed settings
SPECS = {
 "logistic": ("Logistic regression", "Turns a weighted sum into class probabilities.", LogisticRegression, None, "C", [0.01, 0.1, 1, 10, 100], {"max_iter": 2000}),
 "knn": ("K nearest neighbours", "Answers by looking at the most similar rows.", KNC, KNR, "n_neighbors", [1, 3, 5, 7], {}),
 "bayes": ("Naive Bayes", "Uses probabilities, treating features as independent.", GaussianNB, None, "var_smoothing", [1e-9, 1e-6, 1e-3, 0.1, 1], {}),
 "forest": ("Random forest", "Many different trees vote.", RFC, RFR, "n_estimators", [1, 5, 20, 50, 100], {"random_state": 0}),
 "extra": ("Extra trees", "A forest with more random splits.", ETC, ETR, "n_estimators", [1, 5, 20, 50, 100], {"random_state": 0}),
 "boost": ("Gradient boosting", "Each new small tree fixes earlier mistakes.", GBC, GBR, "n_estimators", [1, 5, 20, 50, 100], {"random_state": 0}),
 "ada": ("AdaBoost", "Pays more attention to rows it got wrong.", ABC, ABR, "n_estimators", [1, 5, 20, 50, 100], {"random_state": 0}),
 "neural": ("Neural network", "Layers of neurons trained with Adam.", MLPClassifier, MLPRegressor, "alpha", [1e-4, 1e-2, 0.1, 1, 10], {"max_iter": 600, "random_state": 0}),
}

class Simple(Algorithm):
    scale = True
    def __init__(self, spec):
        self.name, self.about, self.clf, self.reg, self.knob, self.values, self.fixed = spec
        self.tasks = BOTH if self.reg else ("classification",)
    def build(self, task, **extra):
        model = (self.clf if task == "classification" else self.reg)(**self.fixed, **extra)
        if task == "regression" and self.knob == "alpha":
            return TTR(regressor=model, transformer=StandardScaler())
        return model
    def explain(self, model, names, task, log):
        model = getattr(model, "regressor_", model)
        log("How it works", self.about)
        if hasattr(model, "feature_importances_"):
            log("Which features matter most", "Longer bar means more useful.", {n: float(v) for n, v in zip(names, model.feature_importances_)})
        if hasattr(model, "loss_curve_"):
            log("Learning curve", "Loss falling as Adam updates the weights.",
                chart("epoch", "loss", [series("loss", range(len(model.loss_curve_)), model.loss_curve_)]))
        if isinstance(model, LogisticRegression):
            for i, w in enumerate(model.coef_):
                log(f"Weights {i + 1}", "Positive pushes towards the class, negative away.", {n: float(v) for n, v in zip(names, w)})

def lab(algo):
    def run(Xtr, ytr, Xte, yte, names, task, log):
        train, test, models = [], [], []
        for v in [v for v in algo.values if algo.knob != "n_neighbors" or v <= len(Xtr)]:
            m = make_pipeline(StandardScaler(), algo.build(task, **{algo.knob: v})).fit(Xtr, ytr)
            models.append(v)
            train.append(m.score(Xtr, ytr)); test.append(max(m.score(Xte, yte), -1))
        x = range(1, len(models) + 1)
        log(f"Effect of {algo.knob}", f"Steps 1 to {len(models)} use these values: {', '.join(map(str, models))}.",
            chart("setting step", "score", [series("training", x, train), series("testing", x, test)]))
        best = make_pipeline(StandardScaler(), algo.build(task)).fit(Xtr, ytr)
        results(best, Xte, yte, task, log)
    return run

class Clusters(Algorithm):
    name, about, tasks, unsupervised = "K-means clustering", "Group similar rows without a target.", (), True
    def run(self, X, names, target, log):
        ks = range(1, min(8, len(X)) + 1)
        log("How K-means works", "Place k centres, give each row to the nearest one, move each centre to the average of its rows, and repeat.")
        log("Elbow graph", "Pick the k where the line stops dropping sharply.", chart("k", "distance inside groups",
            [series("inertia", ks, [KMeans(k, n_init=10, random_state=0).fit(X).inertia_ for k in ks])]))
        k = min(3, len(X))
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        log("Group sizes (k = 3)", "Rows in each group.", {f"group {i + 1}": int(np.sum(labels == i)) for i in range(k)})
        if X.shape[1] > 1:
            p = PCA(2).fit_transform(X)
            log("The groups", "All features squeezed into two dimensions for drawing.",
                chart("component 1", "component 2", dots=[series(f"group {i + 1}", p[labels == i, 0], p[labels == i, 1]) for i in range(k)]))

class Components(Algorithm):
    name, about, tasks, unsupervised = "PCA", "Compress many columns into a few.", (), True
    def run(self, X, names, target, log):
        m = PCA().fit(X)
        log("How PCA works", "It finds new directions that hold as much of the data's spread as possible.")
        log("Variance explained", "Share of information in each component.", {f"component {i + 1}": float(v) for i, v in enumerate(m.explained_variance_ratio_)})
        log("What makes up component 1", "Longer bar means a bigger part.", {n: float(v) for n, v in zip(names, m.components_[0])})
        if X.shape[1] > 1:
            p = m.transform(X)
            log("The data in two dimensions", "Each dot is a row.", chart("component 1", "component 2", dots=[series("rows", p[:, 0], p[:, 1])]))

for key, spec in SPECS.items():
    REGISTRY[key] = Simple(spec)
    LABS[key] = lab(REGISTRY[key])
REGISTRY["kmeans"], REGISTRY["pca"] = Clusters(), Components()
