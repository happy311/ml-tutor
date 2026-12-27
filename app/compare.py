"""Side-by-side lessons with charts. Uses the kept, unscaled features."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor as TTR
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler as Scale, PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from .algorithms import draw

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
        log(f"Tree using {crit}", f"Training score {m.score(Xtr, ytr):.3f}, testing score {m.score(Xte, yte):.3f}.", {"tree": draw(m, names)})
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
        f"Testing score went from {full.score(Xte, yte):.3f} to {best.score(Xte, yte):.3f}.", {"tree": draw(best, names)})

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
    log("The update rules", " ".join(f"{n}: {r}" for n, r in RULES.items()))
    log("Final loss by optimizer", "Shorter bar is better.", {n: l[-1] for n, (p, l) in runs.items()})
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

def results(model, Xte, yte, task, log):
    if task == "regression":
        actual = yte.to_numpy(float)
        ends = [actual.min(), actual.max()]
        log("Actual against predicted", "The closer the dots are to the line, the better.",
            chart("actual", "predicted", [series("perfect", ends, ends)], [series("test rows", actual, model.predict(Xte))]))
    else:
        pred, actual = model.predict(Xte), yte.to_numpy()
        for c in sorted(np.unique(actual)):
            got, counts = np.unique(pred[actual == c], return_counts=True)
            log(f"Test rows that are really {c}", "What the model predicted for them.",
                {f"predicted {g}": int(n) for g, n in zip(got, counts)})

def svm_pictures(Xtr, ytr, Xte, yte, names, task, log):
    clf = task == "classification"
    cols = names[:2] if clf else names[:1]
    a, b = Xtr[cols].to_numpy(float)[:600], Xte[cols].to_numpy(float)[:600]
    ya, yb = ytr.iloc[:600], yte.iloc[:600]
    sc = Scale().fit(a)
    z = sc.transform(a)
    if clf and len(cols) == 2 and ya.nunique() == 2:
        m = SVC(kernel="linear").fit(z, ya)
        w, c = m.coef_[0], m.intercept_[0]
        j = int(np.argmax(np.abs(w))); k = 1 - j
        lines = []
        for label, level in [("boundary", 0), ("margin −1", -1), ("margin +1", 1)]:
            free = np.linspace(z[:, k].min(), z[:, k].max(), 100)
            solved = (level - c - w[k] * free) / (w[j] or 1e-9)
            p = np.zeros((100, 2)); p[:, k] = free; p[:, j] = solved
            keep = (solved >= z[:, j].min() - 1) & (solved <= z[:, j].max() + 1)
            if keep.sum() > 1: lines.append(series(label, p[keep, 0], p[keep, 1]))
        dots = [series(f"class {v}", z[ya == v, 0], z[ya == v, 1]) for v in m.classes_]
        dots.append(series("support vectors", m.support_vectors_[:, 0], m.support_vectors_[:, 1]))
        log("Margin and support vectors", f"Axes are scaled {cols[0]} and {cols[1]}. Only the support vectors decide where the boundary goes.",
            chart(cols[0], cols[1], lines, dots))
    elif not clf:
        y = ya.to_numpy(float); ys = (y - y.mean()) / (y.std() or 1)
        m = SVR(kernel="linear", epsilon=0.1).fit(z, ys)
        x = np.linspace(z.min(), z.max(), 100); f = m.predict(x.reshape(-1, 1))
        log("The SVR tube", "Points inside the tube cost nothing. Points on or outside it are the support vectors (both axes scaled).",
            chart(cols[0], "target", [series("fit", x, f), series("upper edge", x, f + 0.1), series("lower edge", x, f - 0.1)],
                  [series("rows", z[:, 0], ys), series("support vectors", z[m.support_, 0], ys[m.support_])]))
    model = make_pipeline(Scale(), (SVC if clf else SVR)(kernel="linear"))
    if not clf: model = TTR(regressor=model, transformer=Scale())
    Cs = np.logspace(-2, 2, 9)
    scores = []
    for v in Cs:
        name = "svc__C" if clf else "regressor__svr__C"
        model.set_params(**{name: v}).fit(a, ya)
        scores.append((model.score(a, ya), max(model.score(b, yb), -1)))
    log("Effect of C", "Small C allows more mistakes for a wider margin. Large C tries hard to fit every point.",
        chart("log10(C)", "score", [series("training", np.log10(Cs), [s[0] for s in scores]),
                                    series("testing", np.log10(Cs), [s[1] for s in scores])]))
    results(model.set_params(**{name: 1}).fit(a, ya), b, yb, task, log)

def tree_pictures(Xtr, ytr, Xte, yte, names, task, log):
    clf = task == "classification"
    cls = DecisionTreeClassifier if clf else DecisionTreeRegressor
    cols = names[:2] if clf else names[:1]
    a, ya = Xtr[cols].to_numpy(float), ytr
    for depth in [1, 2, 4, None]:
        m = cls(max_depth=depth, random_state=0).fit(a, ya)
        title = f"Depth {depth}" if depth else "No depth limit"
        if not clf:
            log(title, "A tree predicts in flat steps. More depth means more steps.",
                chart(cols[0], "target", [series(title, *curve(m, a, ya.to_numpy(float), a, ya.to_numpy(float)))],
                      [series("training data", a[:, 0], ya)]))
        elif len(cols) == 2:
            gx, gy = [np.linspace(a[:, i].min(), a[:, i].max(), 30) for i in (0, 1)]
            grid = np.array([[x, y] for x in gx for y in gy])
            index = {c: i for i, c in enumerate(m.classes_)}
            log(title, "Each split cuts the plane with a straight line. Too many cuts chase single points.",
                chart(cols[0], cols[1], dots=[series(str(c), a[ya == c, 0], a[ya == c, 1]) for c in m.classes_],
                      region=[[float(p[0]), float(p[1]), index[c]] for p, c in zip(grid, m.predict(grid))]))
    full = cls(max_depth=4, random_state=0).fit(Xtr, ytr)
    log("Which features matter", "Longer bar means the feature did more of the work.",
        {n: float(v) for n, v in zip(names, full.feature_importances_)})
    results(full, Xte, yte, task, log)

LABS["svm"] = with_extra(LABS["svm"], svm_pictures)
LABS["tree"] = with_extra(LABS["tree"], tree_pictures)
