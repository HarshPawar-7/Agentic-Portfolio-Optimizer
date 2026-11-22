"""Statistical validation: block bootstrap Sharpe CI, paired Sharpe difference
(bootstrap), deflated Sharpe ratio (Bailey & Lopez de Prado 2014)."""
from __future__ import annotations
import numpy as np
from scipy import stats
from src.evaluation.metrics import sharpe

def block_bootstrap_sharpe_ci(returns: np.ndarray, n_boot: int = 1000, block: int = 10,
                              ci: float = 0.95, seed: int = 42) -> tuple[float, float]:
    r = np.asarray(returns, float); n = len(r); rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block)); vals = []
    starts_all = np.arange(n)
    for _ in range(n_boot):
        starts = rng.choice(starts_all, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])[:n]
        vals.append(sharpe(r[idx]))
    lo, hi = np.quantile(vals, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)

def sharpe_difference_test(r1: np.ndarray, r2: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired block bootstrap of Sharpe(r1)-Sharpe(r2) on aligned returns."""
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float); n = len(r1)
    rng = np.random.default_rng(seed); block = 10; n_blocks = int(np.ceil(n / block)); diffs = []
    for _ in range(n_boot):
        starts = rng.choice(np.arange(n), size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block) % n) for s in starts])[:n]
        diffs.append(sharpe(r1[idx]) - sharpe(r2[idx]))
    diffs = np.array(diffs); obs = sharpe(r1) - sharpe(r2)
    p = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))) if obs != 0 else 1.0
    return {"sharpe_diff": float(obs), "ci_lo": float(np.quantile(diffs, 0.025)),
            "ci_hi": float(np.quantile(diffs, 0.975)), "p_value_boot": min(p, 1.0)}

def deflated_sharpe(sharpe_obs: float, n_trials: int, n_obs: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Probability that the true Sharpe > 0 after correcting for n_trials (approx.)."""
    if n_obs <= 2: return 0.0
    e_max = (1 - 0.5772156649) * stats.norm.ppf(1 - 1 / max(n_trials, 1)) + 0.5772156649 * stats.norm.ppf(1 - 1 / (max(n_trials, 1) * np.e))
    sr0 = e_max / np.sqrt(n_obs - 1) if n_trials > 1 else 0.0
    denom = np.sqrt(max(1e-12, 1 - skew * sharpe_obs + (kurt - 1) / 4 * sharpe_obs ** 2))
    z = (sharpe_obs * np.sqrt(n_obs - 1) - sr0 * np.sqrt(n_obs - 1)) / denom if denom > 0 else 0.0
    # simpler standard form:
    z = ((sharpe_obs - sr0) * np.sqrt(n_obs - 1)) / np.sqrt(max(1e-12, 1 - skew * sharpe_obs + (kurt - 1) / 4 * sharpe_obs ** 2))
    return float(stats.norm.cdf(z))
