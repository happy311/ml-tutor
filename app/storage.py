"""Swap this class for S3 or similar when you run more than one server."""
import uuid
from pathlib import Path
import pandas as pd

ROOT = Path("uploads"); ROOT.mkdir(exist_ok=True)

def save(data: bytes) -> str:
    key = uuid.uuid4().hex
    (ROOT / key).write_bytes(data)
    return key

def load(key: str) -> pd.DataFrame:
    if not key.isalnum() or not (ROOT / key).exists():
        raise FileNotFoundError("Upload not found. Please upload again.")
    return pd.read_csv(ROOT / key)
