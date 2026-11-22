"""Optuna tuning on VALIDATION Sharpe only (Hard Rule 2). Search spaces = SPEC §8.3.
Provided and smoke-tested with n_trials=2; the full study is a config option."""
from __future__ import annotations
import numpy as np

def suggest_params(trial, algo: str) -> dict:
    p = {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
         "gamma": trial.suggest_float("gamma", 0.95, 0.999)}
    if algo == "PPO":
        p.update({"n_steps": trial.suggest_categorical("n_steps", [256, 512, 1024, 2048]),
                  "batch_size": trial.suggest_categorical("batch_size", [64, 256, 512]),
                  "clip_range": trial.suggest_float("clip_range", 0.1, 0.3),
                  "ent_coef": trial.suggest_float("ent_coef", 0.0, 0.02), "gae_lambda": trial.suggest_float("gae_lambda", 0.9, 0.99)})
    elif algo == "A2C":
        p.update({"n_steps": trial.suggest_categorical("n_steps", [5, 32, 128]),
                  "ent_coef": trial.suggest_float("ent_coef", 0.0, 0.02), "gae_lambda": trial.suggest_float("gae_lambda", 0.9, 1.0)})
    elif algo == "SAC":
        p.update({"batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
                  "tau": trial.suggest_float("tau", 0.005, 0.02), "buffer_size": 100_000})
    return p
