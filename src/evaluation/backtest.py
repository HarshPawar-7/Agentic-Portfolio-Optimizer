"""Shared backtester. Timing (SPEC §7.3): target weights set at close t are
applied to returns of t+1; cost = kappa * turnover vs drifted weights."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.envs.costs import turnover as _to, cost as _cost, drift as _drift

def run_backtest(returns: pd.DataFrame, target_weights: pd.DataFrame, kappa_bps: float = 5.0) -> dict:
    """target_weights: rows on (a subset of) returns.index[1:] — the weights chosen
    at the close of the *previous* day. Between rows, weights drift.
    The first target row applies to the first return row after its date."""
    rets = returns.values; dates = returns.index
    tw = target_weights.sort_index()
    n_assets = rets.shape[1]
    w = np.zeros(n_assets + 1); w[-1] = 1.0  # start in cash
    port_ret, turn, costs = [], [], []
    weights_hist = []
    tw_dates = list(tw.index)
    for i in range(1, len(dates)):
        prev_date = dates[i - 1]
        if prev_date in tw_dates:
            target = np.zeros(n_assets + 1); target[:n_assets] = tw.loc[prev_date].values; target[-1] = max(0.0, 1 - target[:n_assets].sum())
            t = _to(target, w); c = _cost(t, kappa_bps)
            w = target
        else:
            t, c = 0.0, 0.0
        drifted, gross = _drift(w, rets[i])
        net = gross - c
        w = drifted * (1 - c / (1 + gross)) if (1 + gross) != 0 else drifted  # cost paid from portfolio
        # renormalize drifted after cost drag on value: weights unchanged by a uniform value cost; keep drifted
        w = drifted
        port_ret.append(net); turn.append(t); costs.append(c); weights_hist.append(w.copy())
    idx = dates[1:]
    return {"returns": pd.Series(port_ret, index=idx, name="net_return"),
            "turnover": pd.Series(turn, index=idx), "costs": pd.Series(costs, index=idx),
            "weights": pd.DataFrame(weights_hist, index=idx)}
