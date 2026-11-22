"""Equal Weight (1/N), rebalanced on the given frequency (default monthly)."""
from __future__ import annotations
import numpy as np
import pandas as pd

def target_weights(returns: pd.DataFrame, freq: str = "monthly") -> pd.DataFrame:
    n = returns.shape[1]
    if freq == "daily":
        dates = returns.index[:-1]
    elif freq == "monthly":
        dates = returns.resample("ME").first().dropna().index
        dates = pd.DatetimeIndex([returns.index[returns.index <= d][-1] for d in dates if (returns.index <= d).any()])
        dates = dates.unique()
    else:
        raise ValueError(freq)
    return pd.DataFrame(np.full((len(dates), n), 1.0 / n), index=dates, columns=returns.columns)
