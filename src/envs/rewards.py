"""Reward variants (SPEC §7.4), switchable by config."""
from __future__ import annotations
import numpy as np

class RewardState:
    def __init__(self):
        self.a, self.b = 0.0, 0.0  # differential Sharpe accumulators
        self.peak, self.value = 1.0, 1.0

def compute_reward(kind: str, net_ret: float, gross_ret: float, turnover: float,
                   rolling_vol: float, state: RewardState,
                   lambda_vol: float = 0.5, lambda_dd: float = 0.5, lambda_tau: float = 0.1) -> float:
    state.value *= (1 + net_ret); state.peak = max(state.peak, state.value)
    dd = 1 - state.value / state.peak if state.peak > 0 else 0.0
    base = float(np.log1p(max(net_ret, -0.9999)))
    if kind == "log_return":
        return base
    if kind == "diff_sharpe":
        # Moody & Saffell incremental update, eta=1/252 scale via running decay 0.01
        eta = 0.01
        prev_a, prev_b = state.a, state.b
        state.a = prev_a + eta * (net_ret - prev_a)
        state.b = prev_b + eta * (net_ret ** 2 - prev_b)
        denom = max(state.b - state.a ** 2, 1e-12) ** 1.5
        dsr = (state.b * (net_ret - prev_a) - 0.5 * state.a * (net_ret ** 2 - prev_b)) / denom
        return float(np.clip(dsr, -10, 10))
    if kind == "vol_penalized":
        return float(net_ret - lambda_vol * rolling_vol)
    if kind == "dd_penalized":
        return float(net_ret - lambda_dd * dd)
    if kind == "turnover_penalized":
        return float(base - lambda_tau * turnover)
    if kind == "composite":
        return float(base - lambda_vol * rolling_vol - lambda_dd * dd - lambda_tau * turnover)
    raise ValueError(f"unknown reward {kind}")
