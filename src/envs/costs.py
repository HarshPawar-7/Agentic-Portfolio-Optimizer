"""Shared transaction-cost model — the ONLY cost model used by env and backtester."""
from __future__ import annotations
import numpy as np

def turnover(new_w: np.ndarray, drifted_w: np.ndarray) -> float:
    return float(np.sum(np.abs(np.asarray(new_w, float) - np.asarray(drifted_w, float))))

def cost(turnover_value: float, kappa_bps: float) -> float:
    return float(turnover_value * kappa_bps / 10_000.0)

def drift(weights: np.ndarray, asset_returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Weights after one day of asset returns. Returns (drifted_weights, portfolio_gross_return).
    Cash (last element) earns 0."""
    w = np.asarray(weights, float); r = np.asarray(asset_returns, float)
    gross = float(w[:-1] @ r) if len(w) == len(r) + 1 else float(w @ r)
    grown = w.copy(); grown[:-1] = w[:-1] * (1 + r) if len(w) == len(r) + 1 else w * (1 + r)
    if len(w) == len(r) + 1: grown[-1] = w[-1]
    total = 1 + gross
    return (grown / total if total > 0 else grown), gross
