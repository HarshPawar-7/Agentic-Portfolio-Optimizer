"""PortfolioEnv (Gymnasium), SPEC §7.

Timing: observation at close t contains features up to t and returns up to t.
Action = logits -> softmax weights (long-only, incl. cash as last asset).
Weights are applied to returns of t+1; cost = kappa * turnover vs drifted weights.
This is exactly the shared backtester's dynamics, so an Equal-Weight policy
replayed here reproduces the Phase-3 Equal-Weight backtest (tested).
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from src.envs.costs import turnover as _to, cost as _cost, drift as _drift
from src.envs.rewards import RewardState, compute_reward

def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x); e = np.exp(np.clip(x, -30, 30)); return e / e.sum()

def apply_max_weight(w: np.ndarray, max_w: float, cash_idx: int) -> np.ndarray:
    """Iteratively cap non-cash weights at max_w and renormalize the excess."""
    w = w.copy()
    for _ in range(10):
        over = (w > max_w); over[cash_idx] = False
        if not over.any(): break
        excess = np.sum(w[over] - max_w); w[over] = max_w
        free = ~over; free[cash_idx] = True
        if free.sum() == 0: break
        w[free] += excess * w[free] / max(w[free].sum(), 1e-12)
    s = w.sum()
    return w / s if s > 0 else w

class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, features: np.ndarray, returns: np.ndarray, dates=None,
                 lookback: int = 10, cost_bps: float = 5.0, max_weight: float = 0.35,
                 reward: str = "log_return", lambda_vol: float = 0.5, lambda_dd: float = 0.5,
                 lambda_tau: float = 0.1, episode_len: int | None = None,
                 random_start: bool = False, seed: int | None = None):
        super().__init__()
        assert features.shape[0] == returns.shape[0], "features/returns date misalignment"
        self.features = features.astype(np.float32)          # (T, N, K)
        self.returns = returns.astype(np.float64)            # (T, N) simple returns, row t = return into day t
        self.dates = dates
        self.T, self.N, self.K = features.shape
        self.lookback, self.cost_bps, self.max_weight = lookback, cost_bps, max_weight
        self.reward_kind = reward
        self.lambda_vol, self.lambda_dd, self.lambda_tau = lambda_vol, lambda_dd, lambda_tau
        self.episode_len = episode_len
        self.random_start = random_start
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.N + 1,), dtype=np.float32)
        obs_dim = lookback * self.N * self.K + (self.N + 1) + 3
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # -- internals
    def _obs(self) -> np.ndarray:
        lo = self.t - self.lookback + 1
        window = self.features[lo:self.t + 1]
        recent = self.returns[max(0, self.t - 20):self.t + 1]
        vol = float(np.std(recent)) if len(recent) > 1 else 0.0
        dd = 1 - self.value / self.peak if self.peak > 0 else 0.0
        extra = np.array([np.log(max(self.value, 1e-9)), dd, vol], dtype=np.float32)
        return np.concatenate([window.reshape(-1), self.weights.astype(np.float32), extra]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self._rng = np.random.default_rng(seed)
        last_start = self.T - 2 - (self.episode_len or 0)
        if self.random_start and self.episode_len and last_start > self.lookback:
            self.start = int(self._rng.integers(self.lookback - 1, last_start))
        else:
            self.start = self.lookback - 1
        self.t = self.start
        self.weights = np.zeros(self.N + 1); self.weights[-1] = 1.0  # start in cash
        self.value, self.peak = 1.0, 1.0
        self._rstate = RewardState()
        self._steps = 0
        self.history = {"net_return": [], "turnover": [], "cost": [], "weights": [], "gross_return": []}
        return self._obs(), {}

    def step(self, action):
        logits = np.asarray(action, dtype=np.float64)
        w = apply_max_weight(softmax(logits), self.max_weight, self.N)
        t_turn = _to(w, self.weights); c = _cost(t_turn, self.cost_bps)
        next_ret = self.returns[self.t + 1]                  # returns of t+1 — the only future data, used as outcome
        drifted, gross = _drift(w, next_ret)
        net = gross - c
        self.value *= (1 + net); self.peak = max(self.peak, self.value)
        self.weights = drifted
        recent = np.append(self.history["net_return"][-19:], net)
        rolling_vol = float(np.std(recent)) if len(recent) > 1 else 0.0
        reward = compute_reward(self.reward_kind, net, gross, t_turn, rolling_vol, self._rstate,
                                self.lambda_vol, self.lambda_dd, self.lambda_tau)
        self.history["net_return"].append(net); self.history["turnover"].append(t_turn)
        self.history["cost"].append(c); self.history["weights"].append(w.copy()); self.history["gross_return"].append(gross)
        self.t += 1; self._steps += 1
        terminated = self.value < 0.5
        truncated = self.t >= self.T - 1 or (self.episode_len is not None and self._steps >= self.episode_len)
        info = {"net_return": net, "gross_return": gross, "turnover": t_turn, "cost": c,
                "weights": w.copy(), "value": self.value}
        return self._obs(), float(reward), bool(terminated), bool(truncated), info
