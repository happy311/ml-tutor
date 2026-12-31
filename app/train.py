import copy
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from . import predict, compare, more, pipeline, storage
from .algorithms import REGISTRY

def run(req, log):
    algo = copy.copy(REGISTRY[req.algorithm])
    algo.params = {**algo.inputs, **{k: v for k, v in req.params.items() if k in algo.inputs}}
    df = storage.load(req.csv)
    if getattr(algo, "unsupervised", False):
        features = [c for c in req.features if c in df and c != req.target]
        X = pipeline.encode(df, features, req.types, log)
        X = X.fillna(X.mean()).fillna(0)
        log("No target needed", f"This method ignores {req.target}. Features are scaled to the same spread first.")
        algo.run(StandardScaler().fit_transform(X), list(X.columns), req.target, log)
        return
    if req.target not in df: raise ValueError("Unknown target column.")
    df = df.dropna(subset=[req.target]).reset_index(drop=True)
    if len(df) < 10: raise ValueError("Need at least 10 rows with a target value.")
    log("Data loaded", f"{len(df)} rows have a value for {req.target}.")

    y, n = df[req.target], df[req.target].nunique()
    numeric = pd.api.types.is_numeric_dtype(y)
    task = "regression" if numeric and "regression" in algo.tasks and (n > 10 or "classification" not in algo.tasks) else "classification"
    if task == "regression" and not numeric: raise ValueError("Regression needs a numeric target.")
    if task == "classification":
        if n < 2 or n > 20: raise ValueError("The target needs between 2 and 20 classes.")
        y = y.astype(str)
    log("Task chosen", f"This is a {task} problem ({n} distinct target values).")

    features = [c for c in req.features if c in df and c != req.target]
    X = pipeline.encode(df, features, req.types, log)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    log("Split", f"{len(Xtr)} rows to learn from, {len(Xte)} held back for testing.")
    means = Xtr.mean()
    Xtr, Xte = Xtr.fillna(means).fillna(0), Xte.fillna(means).fillna(0)
    log("Missing values", "Blanks are filled with the training average.")

    keep = pipeline.select(Xtr, ytr, req.threshold, task, log)
    Xtr, Xte = Xtr[keep], Xte[keep]
    raw = Xtr, Xte
    sc = None
    if algo.scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        log("Scaled features", "Each feature now has mean 0 and spread 1.",
            {k: {"mean": round(float(a), 3), "std": round(float(b), 3)} for k, a, b in zip(keep, sc.mean_, sc.scale_)})

    model = algo.build(task).fit(Xtr, ytr)
    algo.explain(model, keep, task, log)
    if req.algorithm == "regression":
        effect = pd.Series(model.coef_ * Xtr.std().to_numpy(), index=keep)
        effect = effect.reindex(effect.abs().sort_values(ascending=False).index)
        log("Which features matter most", "Each coefficient times that feature's typical spread, so different units can be compared. "
            "Longer bar means a bigger effect; red lowers the prediction.", {k: round(float(v), 2) for k, v in effect.items()})
    metric = "R²" if task == "regression" else "Accuracy"
    log("Test result", f"{metric} on unseen rows: {model.score(Xte, yte):.3f}")
    compare.LABS[req.algorithm](raw[0], ytr, raw[1], yte, keep, task, log)
    return predict.build(df, features, req.types, keep, means, sc, model)
