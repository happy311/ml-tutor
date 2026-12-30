import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from .base import Algorithm

def draw(m, names, i=0, depth=0):
    """Turns a fitted tree into nested nodes for the page (first 4 levels)."""
    t = m.tree_
    rows = int(t.n_node_samples[i])
    if hasattr(m, "classes_"):
        result = f"class {m.classes_[t.value[i][0].argmax()]}"
    else:
        result = f"value {t.value[i][0][0]:.2f}"
    if t.children_left[i] == -1:
        return {"label": result, "rows": rows}
    if depth == 4:
        return {"label": "more splits below", "rows": rows}
    return {"label": f"{names[t.feature[i]]} ≤ {t.threshold[i]:.2f}", "rows": rows,
            "kids": [draw(m, names, c, depth + 1) for c in (t.children_left[i], t.children_right[i])]}

class Regression(Algorithm):
    name, about, tasks = "Linear regression", "Predict a number with an equation.", ("regression",)
    def build(self, task): return LinearRegression()
    def explain(self, m, names, task, log):
        coefs = {n: round(float(c), 4) for n, c in zip(names, m.coef_)}
        log("Coefficients", "How much the prediction changes when a feature rises by 1, others fixed.", {"table": coefs})
        eq = f"y = {m.intercept_:.4f} " + " ".join(f"{'+' if c >= 0 else '-'} {abs(c):.4f}*{n}" for n, c in coefs.items())
        log("Your equation", eq)

class SVM(Algorithm):
    name, about, tasks, scale = "Support vector machine", "Find the boundary with the widest margin.", ("classification", "regression"), True
    def build(self, task): return SVC(kernel="linear") if task == "classification" else SVR(kernel="linear")
    def explain(self, m, names, task, log):
        log("Support vectors", f"{len(m.support_)} training rows define the model. First five shown (scaled values).",
            [dict(zip(names, map(float, np.round(v, 3)))) for v in m.support_vectors_[:5]])
        for i, (w, b) in enumerate(zip(m.coef_, m.intercept_)):
            values = {n: round(float(c), 4) for n, c in zip(names, w)}
            values["bias"] = round(float(b), 4)
            label = "Boundary" if task == "classification" else "Fitted line"
            log(f"{label} {i + 1}", "Weights on scaled features: f(x) = w·x + b.", values)
        if task == "classification" and len(m.classes_) == 2:
            log("Margin", f"Width is 2 / ||w|| = {2 / np.linalg.norm(m.coef_[0]):.3f}. f(x) > 0 means {m.classes_[1]}.")

class Tree(Algorithm):
    name, about, tasks = "Decision tree", "Split the data with yes/no questions.", ("classification", "regression")
    def build(self, task):
        cls = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
        return cls(max_depth=4, random_state=0)
    def explain(self, m, names, task, log):
        log("The tree", "Read from the top: follow the condition that is true for your row.", {"tree": draw(m, names)})
        log("Feature importance", "Share of the tree's improvement that came from each feature.",
            {n: round(float(v), 3) for n, v in zip(names, m.feature_importances_)})

REGISTRY = {"regression": Regression(), "svm": SVM(), "tree": Tree()}
