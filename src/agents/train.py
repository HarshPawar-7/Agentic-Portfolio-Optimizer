"""Config-driven SB3 training (PPO / A2C / SAC) with validation-Sharpe checkpointing."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO, A2C, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from src.envs.portfolio_env import PortfolioEnv
from src.evaluation.metrics import sharpe

ALGOS = {"PPO": PPO, "A2C": A2C, "SAC": SAC}

def make_env(features, returns, env_cfg: dict, seed: int, random_start: bool = True, split: str = "train"):
    def _f():
        return PortfolioEnv(features, returns, lookback=env_cfg.get("lookback", 10),
                            cost_bps=env_cfg.get("cost_bps", 5), max_weight=env_cfg.get("max_weight", 0.35),
                            reward=env_cfg.get("reward", "log_return"),
                            lambda_vol=env_cfg.get("lambda_vol", 0.5), lambda_dd=env_cfg.get("lambda_dd", 0.5),
                            lambda_tau=env_cfg.get("lambda_tau", 0.1),
                            episode_len=env_cfg.get("episode_len", 252) if split == "train" else None,
                            random_start=random_start, seed=seed)
    return _f

def evaluate_policy(model, features, returns, env_cfg: dict, seed: int = 123) -> dict:
    env = PortfolioEnv(features, returns, lookback=env_cfg.get("lookback", 10),
                       cost_bps=env_cfg.get("cost_bps", 5), max_weight=env_cfg.get("max_weight", 0.35),
                       reward=env_cfg.get("reward", "log_return"), episode_len=None, random_start=False, seed=seed)
    obs, _ = env.reset(seed=seed); done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action); done = term or trunc
    rets = np.array(env.history["net_return"])
    from src.evaluation.metrics import summarize
    return {"metrics": summarize(rets, np.array(env.history["turnover"]), np.array(env.history["cost"])),
            "returns": rets, "weights": np.array(env.history["weights"]),
            "turnover": np.array(env.history["turnover"]), "costs": np.array(env.history["cost"])}

class ValSharpeCallback(BaseCallback):
    """Every `eval_freq` steps, run a deterministic validation episode; keep the best Sharpe."""
    def __init__(self, val_features, val_returns, env_cfg, eval_freq: int = 5000, verbose: int = 0):
        super().__init__(verbose); self.vf, self.vr, self.cfg, self.freq = val_features, val_returns, env_cfg, eval_freq
        self.best_sharpe, self.history = -1e9, []
    def _on_step(self) -> bool:
        if self.n_calls % self.freq == 0:
            try:
                res = evaluate_policy(self.model, self.vf, self.vr, self.cfg)
                s = res["metrics"]["sharpe"]; self.history.append({"step": int(self.num_timesteps), "val_sharpe": float(s)})
                if s > self.best_sharpe: self.best_sharpe = float(s)
            except Exception as e:  # never kill training on an eval hiccup
                self.history.append({"step": int(self.num_timesteps), "error": str(e)})
        return True

def train_agent(algo: str, algo_cfg: dict, env_cfg: dict, train_f, train_r, val_f, val_r,
                seed: int, out_dir: Path, total_timesteps: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_envs = int(algo_cfg.get("n_envs", 1)) if algo != "SAC" else 1
    factories = [make_env(train_f, train_r, env_cfg, seed + i) for i in range(max(n_envs, 1))]
    vec = SubprocVecEnv(factories) if n_envs > 1 else DummyVecEnv(factories)
    cls = ALGOS[algo]
    kwargs = {k: v for k, v in algo_cfg.items() if k not in ("algorithm", "total_timesteps", "n_envs")}
    if algo == "SAC":
        kwargs = {k: kwargs[k] for k in ("learning_rate", "buffer_size", "batch_size", "gamma", "tau", "ent_coef") if k in kwargs}
    elif algo == "PPO":
        kwargs = {k: kwargs[k] for k in ("learning_rate", "n_steps", "batch_size", "gamma", "gae_lambda", "clip_range", "ent_coef") if k in kwargs}
    else:
        kwargs = {k: kwargs[k] for k in ("learning_rate", "n_steps", "gamma", "gae_lambda", "ent_coef") if k in kwargs}
    model = cls("MlpPolicy", vec, seed=seed, verbose=0, **kwargs)
    cb = ValSharpeCallback(val_f, val_r, env_cfg, eval_freq=1000)
    steps = int(total_timesteps or algo_cfg.get("total_timesteps", 30000))
    model.learn(total_timesteps=steps, callback=cb)
    model.save(str(out_dir / "model"))
    vec.close()
    final_val = evaluate_policy(model, val_f, val_r, env_cfg)["metrics"]["sharpe"]
    best_val = max(cb.best_sharpe if cb.history else -1e9, float(final_val))
    manifest = {"algorithm": algo, "seed": seed, "total_timesteps": steps,
                "best_val_sharpe": best_val, "final_val_sharpe": float(final_val), "val_history": cb.history,
                "algo_cfg": algo_cfg, "env_cfg": env_cfg}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest
