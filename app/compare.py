"""Side-by-side lessons with charts. Uses the kept, unscaled features."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor as TTR
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler as Scale, PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

def pts(x, y):
    return [[float(a), float(b)] for a, b in zip(x, y)][:200]

def chart(x, y, lines=(), dots=(), region=()):
    return {"chart": {"x": x, "y": y, "lines": list(lines), "dots": list(dots), "region": list(region)}}

def series(name, x, y):
    return {"name": name, "pts": pts(x, y)}

def data_dots(a, ya, b, yb):
    return [series("training data", a, ya), series("testing data", b, yb)]

def curve(model, a, ya, b, yb):
    grid = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 100)
    pad = (ya.max() - ya.min()) / 2
    out = np.clip(model.predict(grid.reshape(-1, 1)), ya.min() - pad, ya.max() + pad)
    return grid, out

def regression(Xtr, ytr, Xte, yte, names, task, log):
    f = names[0]
    a, b = Xtr[[f]].to_numpy()[:30], Xte[[f]].to_numpy()
    ya, yb = ytr.to_numpy(float)[:30], yte.to_numpy(float)
    log("Regularization lab", f"We bend a degree-8 curve through {f} using at most 30 training rows, so overfitting is easy to see. "
        "A penalty on large weights calms the curve.")
    def fit(reg):
        inner = make_pipeline(Scale(), PolynomialFeatures(8, include_bias=False), Scale(), reg)
        return TTR(regressor=inner, transformer=Scale()).fit(a, ya)
    for title, reg, why in [
        ("No regularization", LinearRegression(), "Free to chase every training point. Good training score with a worse testing score means overfitting."),
        ("Ridge (L2)", Ridge(alpha=1), "Penalizes squared weights: all of them shrink, but rarely to zero."),
        ("Lasso (L1)", Lasso(alpha=0.05, max_iter=20000), "Penalizes absolute weights: some become exactly zero, which removes terms.")]:
        m = fit(reg)
        used = int(np.sum(np.abs(m.regressor_[-1].coef_) > 1e-8))
        log(title, f"{why} Training R² {m.score(a, ya):.3f}, testing R² {m.score(b, yb):.3f}, terms used {used} of 8.",
            chart(f, "target", [series(title, *curve(m, a, ya, b, yb))], data_dots(a[:, 0], ya, b[:, 0], yb)))
    alphas = np.logspace(-3, 2, 20)
    for title, cls in [("Ridge", Ridge), ("Lasso", Lasso)]:
        ms = [fit(cls(alpha=v)) for v in alphas]
        log(f"{title}: how strong should the penalty be?", "Left is weak (can overfit), right is strong (can underfit).",
            chart("log10(alpha)", "R²", [series("training", np.log10(alphas), [max(m.score(a, ya), -1) for m in ms]),
                                         series("testing", np.log10(alphas), [max(m.score(b, yb), -1) for m in ms])]))

def svm(Xtr, ytr, Xte, yte, names, task, log):
    cls = SVC if task == "classification" else SVR
    cols = names[:2] if task == "classification" else names[:1]
    a, b = Xtr[cols].to_numpy(float)[:600], Xte[cols].to_numpy(float)[:600]
    ya, yb = ytr.iloc[:600], yte.iloc[:600]
    log("Kernel lab", f"Same data ({', '.join(cols)}), three shapes: linear is straight, polynomial bends, RBF follows local neighbourhoods.")
    for kernel in ["linear", "poly", "rbf"]:
        svc = cls(kernel=kernel)
        m = make_pipeline(Scale(), svc)
        if task == "regression": m = TTR(regressor=m, transformer=Scale())
        m.fit(a, ya)
        text = f"Training score {m.score(a, ya):.3f}, testing score {m.score(b, yb):.3f}."
        if task == "regression":
            picture = chart(cols[0], "target", [series(kernel, *curve(m, a, ya, b, yb))], data_dots(a[:, 0], ya, b[:, 0], yb))
        elif len(cols) == 2:
            gx, gy = [np.linspace(a[:, i].min(), a[:, i].max(), 30) for i in (0, 1)]
            grid = np.array([[x, y] for x in gx for y in gy])
            index = {c: i for i, c in enumerate(m.classes_)}
            region = [[float(p[0]), float(p[1]), index[c]] for p, c in zip(grid, m.predict(grid))]
            dots = [series(str(c), a[ya == c, 0], a[ya == c, 1]) for c in m.classes_]
            picture = chart(cols[0], cols[1], dots=dots, region=region)
        else:
            picture = None
        log(f"{kernel} kernel", text, picture)

def tree(Xtr, ytr, Xte, yte, names, task, log):
    clf = task == "classification"
    cls = DecisionTreeClassifier if clf else DecisionTreeRegressor
    if clf:
        log("Split cost: Gini and entropy", "Gini = 1 − Σp². Entropy = −Σp·log₂p. Both are 0 for a pure node; the tree picks the split that lowers the cost most.")
        p = np.linspace(0.001, 0.999, 60)
        log("Cost curves for two classes", "Both peak at a 50/50 mix.", chart("share of one class", "impurity", [
            series("gini", p, 2 * p * (1 - p)), series("entropy", p, -p * np.log2(p) - (1 - p) * np.log2(1 - p))]))
    for crit in (["gini", "entropy"] if clf else ["squared_error", "absolute_error"]):
        m = cls(criterion=crit, max_depth=4, random_state=0).fit(Xtr, ytr)
        log(f"Tree using {crit}", f"Training score {m.score(Xtr, ytr):.3f}, testing score {m.score(Xte, yte):.3f}.", export_text(m, feature_names=names))
    full = cls(random_state=0).fit(Xtr, ytr)
    alphas = np.unique(np.clip(full.cost_complexity_pruning_path(Xtr, ytr).ccp_alphas, 0, None))[:-1]
    if len(alphas) == 0: return
    alphas = alphas[np.unique(np.linspace(0, len(alphas) - 1, 15).astype(int))]
    ms = [cls(ccp_alpha=v, random_state=0).fit(Xtr, ytr) for v in alphas]
    step = range(len(ms))
    log("Pruning (trimming)", "Each step to the right cuts more weak branches. Training score falls; testing score can improve.",
        chart("pruning step", "score", [series("training", step, [m.score(Xtr, ytr) for m in ms]),
                                        series("testing", step, [max(m.score(Xte, yte), -1) for m in ms])]))
    cv = KFold(3, shuffle=True, random_state=0)
    best = ms[int(np.argmax([cross_val_score(m, Xtr, ytr, cv=cv).mean() for m in ms]))]
    log("Before and after pruning", f"Cross-validation on training data chose this size: {full.get_n_leaves()} leaves cut to {best.get_n_leaves()}. "
        f"Testing score went from {full.score(Xte, yte):.3f} to {best.score(Xte, yte):.3f}.", export_text(best, feature_names=names, max_depth=5))

LABS = {"regression": regression, "svm": svm, "tree": tree}

def optimize(name, grad, loss, w, steps=150):
    """Plain NumPy versions of the common optimizers. Returns the weight path and losses."""
    rng = np.random.default_rng(0)
    m, v = np.zeros_like(w), np.zeros_like(w)
    path, losses = [w.copy()], [loss(w)]
    for t in range(1, steps + 1):
        g = grad(w, rng if name == "SGD (mini-batch)" else None)
        if name == "Momentum":
            m = 0.9 * m + g; w = w - 0.03 * m
        elif name == "RMSProp":
            v = 0.9 * v + 0.1 * g * g; w = w - 0.05 * g / (np.sqrt(v) + 1e-8)
        elif name == "Adam":
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            w = w - 0.1 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        else:
            w = w - (0.05 if rng is not None and name.startswith("SGD") else 0.1) * g
        path.append(w.copy()); losses.append(loss(w))
    return np.array(path), losses

RULES = {
    "Gradient descent": "w = w − lr·g, using every row each step.",
    "SGD (mini-batch)": "Same rule, but g comes from 8 random rows: cheaper and noisier.",
    "Momentum": "m = 0.9m + g, then w = w − lr·m. It builds up speed in a steady direction.",
    "RMSProp": "v = 0.9v + 0.1g², then w = w − lr·g/√v. Each weight gets its own step size.",
    "Adam": "Momentum and RMSProp together, with a correction for the early steps."}

def race(X, y, kind, log):
    """kind is 'squared', 'hinge' or 'eps' (the SVR tube)."""
    def loss(w):
        out = X @ w
        if kind == "squared": return float(np.mean((out - y) ** 2) / 2)
        e = np.maximum(0, 1 - y * out) if kind == "hinge" else np.maximum(0, np.abs(out - y) - 0.1)
        return float(e.mean() + 0.005 * w[0] ** 2)
    def grad(w, rng):
        i = rng.integers(0, len(y), 8) if rng is not None else slice(None)
        A, t = X[i], y[i]
        out = A @ w
        if kind == "squared": return A.T @ (out - t) / len(t)
        d = -t * (t * out < 1) if kind == "hinge" else np.sign(out - t) * (np.abs(out - t) > 0.1)
        return A.T @ d / len(t) + np.array([0.01 * w[0], 0])
    runs = {}
    for name, rule in RULES.items():
        path, losses = optimize(name, grad, loss, np.array([-2.0, 2.0]))
        runs[name] = path, losses
        log(name, f"{rule} Final loss {losses[-1]:.4f}, weight {path[-1][0]:.3f}, bias {path[-1][1]:.3f}.",
            chart("weight", "bias", [series(name, path[:, 0], path[:, 1])]))
    log("Race: loss over time", "Lower and sooner is better. Results depend on the learning rates chosen.",
        chart("step", "loss", [series(n, range(len(l)), l) for n, (p, l) in runs.items()]))
    log("Race: paths through weight space", "All start at the same point and head for the minimum.",
        chart("weight", "bias", [series(n, p[:, 0], p[:, 1]) for n, (p, l) in runs.items()]))

def design(x):
    """One feature plus bias. The 1.5 shift stretches the loss valley so optimizers differ."""
    z = (x - x.mean()) / (x.std() or 1)
    return np.column_stack([z + 1.5, np.ones_like(z)])

def weights_lab(Xtr, ytr, names, log):
    X = design(Xtr[names[0]].to_numpy(float))
    y = ytr.to_numpy(float); y = (y - y.mean()) / (y.std() or 1)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    log("How weights are found: exact solution", f"Least squares solves (XᵀX)w = Xᵀy in one go: weight {w[0]:.3f}, bias {w[1]:.3f} "
        f"(using {names[0]}, rescaled). The optimizers below walk towards this answer step by step.")
    race(X, y, "squared", log)

def margin_lab(Xtr, ytr, names, task, log):
    X = design(Xtr[names[0]].to_numpy(float))
    if task == "classification":
        first = sorted(ytr.unique())[0]
        y, kind = np.where(ytr == first, 1.0, -1.0), "hinge"
        note = f"Hinge loss max(0, 1 − y·f(x)), class {first} against the rest."
    else:
        y = ytr.to_numpy(float); y, kind = (y - y.mean()) / (y.std() or 1), "eps"
        note = "Epsilon-insensitive loss: errors smaller than 0.1 cost nothing."
    log("How a linear SVM can learn", f"{note} Uses {names[0]} only. Note: scikit-learn's SVM above actually uses the SMO solver; "
        "these optimizers are another way to lower a similar cost.")
    race(X, y, kind, log)

def split_lab(Xtr, ytr, Xte, yte, names, task, log):
    log("How a tree learns", "A tree has no weights and no gradient, so Adam or RMSProp do not apply. It tries many thresholds and keeps the cheapest split.")
    x = Xtr[names[0]].to_numpy(float)
    y = ytr.to_numpy()
    def cost(part):
        if task == "regression": return float(np.var(part.astype(float)))
        p = np.unique(part, return_counts=True)[1] / len(part)
        return float(1 - np.sum(p ** 2))
    u = np.unique(x)
    mids = (u[:-1] + u[1:]) / 2
    if len(mids) > 100: mids = np.quantile(mids, np.linspace(0, 1, 100))
    if len(mids):
        costs = [(cost(y[x <= t]) * np.sum(x <= t) + cost(y[x > t]) * np.sum(x > t)) / len(y) for t in mids]
        log(f"Searching for a split on {names[0]}", f"The lowest point is at {names[0]} ≤ {mids[int(np.argmin(costs))]:.3f}.",
            chart("threshold", "cost after split", [series("cost", mids, costs)]))
    cls = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
    depths = range(1, 11)
    ms = [cls(max_depth=d, random_state=0).fit(Xtr, ytr) for d in depths]
    log("Depth against score", "A widening gap between the lines is overfitting.",
        chart("max depth", "score", [series("training", depths, [m.score(Xtr, ytr) for m in ms]),
                                     series("testing", depths, [max(m.score(Xte, yte), -1) for m in ms])]))

def with_extra(base, extra):
    def run(Xtr, ytr, Xte, yte, names, task, log):
        base(Xtr, ytr, Xte, yte, names, task, log)
        extra(Xtr, ytr, Xte, yte, names, task, log)
    return run

LABS = {
    "regression": with_extra(regression, lambda a, ya, b, yb, n, t, log: weights_lab(a, ya, n, log)),
    "svm": with_extra(svm, lambda a, ya, b, yb, n, t, log: margin_lab(a, ya, n, t, log)),
    "tree": with_extra(tree, split_lab)}
