"""Performance metrics — pure functions, unit-tested against hand-computed values."""
from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252

def equity_curve(returns: np.ndarray, start: float = 1.0) -> np.ndarray:
    return start * np.cumprod(1 + np.asarray(returns, dtype=float))

def annualized_return(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float); n = len(r)
    if n == 0: return 0.0
    total = np.prod(1 + r)
    return float(total ** (TRADING_DAYS / n) - 1) if total > 0 else -1.0

def annualized_vol(returns: np.ndarray) -> float:
    return float(np.std(np.asarray(returns, dtype=float), ddof=1) * np.sqrt(TRADING_DAYS)) if len(returns) > 1 else 0.0

def sharpe(returns: np.ndarray, rf_annual: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float); ex = r - rf_annual / TRADING_DAYS
    sd = np.std(ex, ddof=1)
    return float(np.mean(ex) / sd * np.sqrt(TRADING_DAYS)) if sd > 1e-12 else 0.0

def sortino(returns: np.ndarray, rf_annual: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float); ex = r - rf_annual / TRADING_DAYS
    downside = ex[ex < 0]; dd = np.sqrt(np.mean(downside ** 2)) if len(downside) else 0.0
    return float(np.mean(ex) / dd * np.sqrt(TRADING_DAYS)) if dd > 0 else 0.0

def drawdown_series(returns: np.ndarray) -> np.ndarray:
    eq = equity_curve(returns); peak = np.maximum.accumulate(eq)
    return eq / peak - 1.0

def max_drawdown(returns: np.ndarray) -> float:
    return float(np.min(drawdown_series(returns))) if len(returns) else 0.0

def drawdown_stats(returns: np.ndarray) -> dict:
    dd = drawdown_series(returns)
    in_dd = dd < -1e-12
    durations, cur = [], 0
    for x in in_dd:
        if x: cur += 1
        elif cur: durations.append(cur); cur = 0
    if cur: durations.append(cur)
    return {"max_drawdown": float(dd.min()) if len(dd) else 0.0,
            "avg_drawdown": float(dd[in_dd].mean()) if in_dd.any() else 0.0,
            "max_dd_duration_days": int(max(durations)) if durations else 0}

def calmar(returns: np.ndarray) -> float:
    mdd = abs(max_drawdown(returns))
    return float(annualized_return(returns) / mdd) if mdd > 0 else 0.0

def var_cvar(returns: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    r = np.sort(np.asarray(returns, dtype=float)); k = max(1, int((1 - level) * len(r)))
    return float(-r[k - 1]), float(-np.mean(r[:k]))

def alpha_beta(returns: np.ndarray, benchmark: np.ndarray) -> tuple[float, float]:
    r, b = np.asarray(returns, float), np.asarray(benchmark, float)
    if np.var(b) == 0: return 0.0, 0.0
    beta = float(np.cov(r, b, ddof=1)[0, 1] / np.var(b, ddof=1))
    alpha = float((np.mean(r) - beta * np.mean(b)) * TRADING_DAYS)
    return alpha, beta

def concentration(weights: np.ndarray) -> dict:
    w = np.asarray(weights, float)
    hhi = float(np.sum(w ** 2))
    return {"hhi": hhi, "effective_n": float(1 / hhi) if hhi > 0 else 0.0, "max_weight": float(w.max()) if len(w) else 0.0}

def summarize(returns: np.ndarray, turnover: np.ndarray | None = None, costs: np.ndarray | None = None,
              rf_annual: float = 0.0, benchmark: np.ndarray | None = None) -> dict:
    r = np.asarray(returns, float)
    out = {"ann_return": annualized_return(r), "ann_vol": annualized_vol(r),
           "sharpe": sharpe(r, rf_annual), "sortino": sortino(r, rf_annual),
           "calmar": calmar(r), "cumulative_return": float(np.prod(1 + r) - 1),
           "win_rate": float(np.mean(r > 0)), **drawdown_stats(r)}
    var, cvar = var_cvar(r); out["var_95_daily"] = var; out["cvar_95_daily"] = cvar
    if turnover is not None:
        out["ann_turnover"] = float(np.mean(turnover) * TRADING_DAYS)
    if costs is not None:
        out["cost_drag_ann"] = float(np.mean(costs) * TRADING_DAYS)
    if benchmark is not None:
        a, b = alpha_beta(r, benchmark); out["alpha_ann"] = a; out["beta"] = b
    return out
