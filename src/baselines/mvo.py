"""Mean-Variance Optimization: max-Sharpe, long-only, max-weight cap,
Ledoit-Wolf covariance, rolling 252-day window, monthly rebalance.
Solved with scipy SLSQP (DECISIONS D4) — same QP as the cvxpy formulation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

def _max_sharpe(mu: np.ndarray, cov: np.ndarray, max_w: float, rf_daily: float = 0.0) -> np.ndarray:
    n = len(mu)
    def neg_sharpe(w):
        var = w @ cov @ w
        if var <= 1e-14: return 0.0
        return -((w @ mu - rf_daily) / np.sqrt(var))
    res = minimize(neg_sharpe, np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0.0, max_w)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
                   options={"maxiter": 300})
    w = res.x if res.success or res.x is not None else np.full(n, 1 / n)
    w = np.clip(w, 0, max_w); s = w.sum()
    return w / s if s > 0 else np.full(n, 1 / n)

def target_weights_for_window(full_returns: pd.DataFrame, start: str, end: str,
                                window: int = 252, max_weight: float = 0.35) -> pd.DataFrame:
    """MVO targets for a backtest window [start, end], warm-started fairly:
    the first row is dated at the window's first trading day and computed from
    the trailing `window` days *before* the window (past data only — no leakage),
    so MVO is invested from day 1 like every other strategy."""
    tw = target_weights(full_returns, window=window, max_weight=max_weight)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    in_win = tw[(tw.index >= lo) & (tw.index <= hi)]
    first_day = full_returns.index[full_returns.index >= lo][0]
    before = tw[tw.index < lo]
    if len(before):
        warm = before.iloc[[-1]].copy(); warm.index = [first_day]
        out = pd.concat([warm, in_win[in_win.index > first_day]])
    else:
        out = in_win
    return out

def target_weights(returns: pd.DataFrame, window: int = 252, max_weight: float = 0.35) -> pd.DataFrame:
    """Weights decided at close t use returns up to and including t only."""
    month_ends = returns.resample("ME").first().dropna().index
    rows, idx = [], []
    for d in month_ends:
        pos = returns.index.get_indexer([d], method="pad")[0]
        if pos < window: continue
        hist = returns.iloc[pos - window + 1: pos + 1]
        mu = hist.mean().values
        cov = LedoitWolf().fit(hist.values).covariance_
        rows.append(_max_sharpe(mu, cov, max_weight)); idx.append(returns.index[pos])
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=returns.columns)
