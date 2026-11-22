"""Buy and Hold: equal initial allocation at the first close, never rebalanced."""
from __future__ import annotations
import numpy as np
import pandas as pd

def target_weights(returns: pd.DataFrame) -> pd.DataFrame:
    n = returns.shape[1]
    return pd.DataFrame([np.full(n, 1.0 / n)], index=[returns.index[0]], columns=returns.columns)
