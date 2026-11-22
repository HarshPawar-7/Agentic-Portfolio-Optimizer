"""Load the processed feature store and slice by split — the one way scripts get data."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.utils.config import ROOT, load_config

PROC = ROOT / "data" / "processed"

def load_returns() -> pd.DataFrame:
    z = np.load(PROC / "returns.npz")
    return pd.DataFrame(z["values"], index=pd.to_datetime(z["dates"]), columns=list(z["tickers"]))

def load_group(group: str) -> np.ndarray:
    return np.load(PROC / f"features_{group.replace('+','_')}.npy")

def split_slice(dates: pd.DatetimeIndex, split: str) -> slice:
    cfg = load_config("data.yaml")["splits"][split]
    lo, hi = pd.Timestamp(cfg[0]), pd.Timestamp(cfg[1])
    idx = np.where((dates >= lo) & (dates <= hi))[0]
    return slice(int(idx.min()), int(idx.max()) + 1)

def split_arrays(group: str, split: str):
    rets = load_returns(); feats = load_group(group); sl = split_slice(rets.index, split)
    return feats[sl], rets.values[sl], rets.index[sl]

def schema() -> dict:
    return json.loads((PROC / "schema.json").read_text())
