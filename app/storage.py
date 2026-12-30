"""Datasets are never saved: the browser sends the CSV with each request."""
import io
import pandas as pd

def load(text: str) -> pd.DataFrame:
    if len(text) > 5 * 1024 * 1024:
        raise ValueError("File is larger than 5 MB.")
    return pd.read_csv(io.StringIO(text))
