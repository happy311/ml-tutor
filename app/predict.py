"""Builds a predictor that keeps the model and category lists, not the dataset."""
import numpy as np
import pandas as pd
from . import pipeline

def build(df, features, types, keep, means, scaler, model):
    used = [c for c in features if any(k == c or k.startswith(c + "_") for k in keep)]
    cats = {c: sorted(df[c].astype("string").fillna("missing").astype(str).unique()) for c in features if types[c] != "number"}
    n = max([len(v) for v in cats.values()], default=1)
    ref = pd.DataFrame({c: [cats[c][i % len(cats[c])] if c in cats else None for i in range(n)] for c in features})
    fields = [{"name": c, "options": cats.get(c),
               "value": "" if c in cats else round(float(pd.to_numeric(df[c], errors="coerce").mean()), 3)} for c in used]

    def run(values):
        row = {}
        for c in features:
            v = str(values.get(c, "")).strip()
            if c in cats:
                if v and v not in cats[c]: raise ValueError(f"Unknown value for {c}.")
                row[c] = v or cats[c][0]
            else:
                row[c] = float(v) if v else None
        X = pipeline.encode(pd.concat([ref, pd.DataFrame([row])], ignore_index=True), features, types, lambda *a: None)
        x = X.tail(1).reindex(columns=keep, fill_value=0).astype(float).fillna(means).fillna(0)
        x = scaler.transform(x) if scaler else x
        out = model.predict(x)[0]
        result = {"prediction": str(out) if isinstance(out, str) else round(float(out), 4)}
        if hasattr(model, "predict_proba"):
            result["chances"] = {str(c): round(float(p), 3) for c, p in zip(model.classes_, model.predict_proba(x)[0])}
        return result
    return {"fields": fields, "run": run}
