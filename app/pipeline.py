import warnings
import pandas as pd

def guess_type(s: pd.Series) -> str:
    n = s.nunique()
    if n <= 1: return "ignore"
    if pd.api.types.is_numeric_dtype(s):
        if pd.api.types.is_integer_dtype(s) and n == len(s) and "id" in str(s.name).lower():
            return "ignore"
        return "category" if n <= 5 else "number"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if pd.to_datetime(s.dropna(), errors="coerce").notna().mean() > 0.9:
            return "ignore"
    return "category" if n <= 20 else "ignore"

def encode(df, features, types, log):
    parts, onehot = [], {}
    for col in features:
        s, kind = df[col], types[col]
        if kind == "number":
            parts.append(pd.to_numeric(s, errors="coerce").rename(col))
            continue
        s = s.astype("string").fillna("missing").astype(str)
        if kind == "ordered":
            found = list(s.unique())
            rank = {"low": 0, "medium": 1, "high": 2}
            order = sorted(found, key=lambda v: (rank.get(v.lower(), 3), v))
            mapping = {v: i for i, v in enumerate(order)}
            parts.append(s.map(mapping).rename(col))
            log(f"Label encoded {col}", "Why label encoding: you marked this as ordered, so one column of ranks keeps that order (low < high). Check the ranking below. Its drawback is that it treats the gaps as equal.", mapping)
        else:
            d = pd.get_dummies(s, prefix=col, drop_first=True, dtype=float)
            parts.append(d)
            onehot[col] = {"cols": [c[len(col) + 1:] for c in d.columns],
                           "rows": [[v, *[int(f"{col}_{v}" == c) for c in d.columns]] for v in sorted(s.unique())]}
    if not parts: raise ValueError("Pick at least one input column.")
    if onehot:
        log("One-hot encoding", "These values have no order, so each value gets its own yes/no column. A filled square means 1. "
            "A row with no filled square is the baseline value.", {"grids": onehot})
    return pd.concat(parts, axis=1)

def select(X, y, threshold, task, log):
    """Uses training rows only, so the test score stays honest."""
    Y = y.to_frame() if task == "regression" else pd.get_dummies(y, dtype=float)
    score = pd.DataFrame({c: X.corrwith(Y[c]).abs() for c in Y}).max(axis=1).fillna(0)
    log("Correlation with target", f"We keep features with |r| of at least {threshold}.", {"bars": score.sort_values(ascending=False).round(3).to_dict(), "cut": threshold})
    kept = []
    corr = X.corr().abs()
    for c in score.sort_values(ascending=False).index:
        if score[c] < threshold: continue
        twin = next((k for k in kept if corr.loc[c, k] > 0.9), None)
        if twin: log(f"Dropped {c}", f"It nearly repeats {twin} (correlation above 0.9).")
        else: kept.append(c)
    if not kept: raise ValueError("No feature passed the threshold. Lower it and run again.")
    log("Features kept", f"{len(kept)} of {X.shape[1]} features are used.", kept)
    return kept
