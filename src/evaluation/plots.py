"""Figures: equity curves, drawdowns, weight heatmaps."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.evaluation.metrics import equity_curve, drawdown_series

FIG = Path(__file__).resolve().parents[2] / "reports" / "figures"

def equity_and_drawdown(series: dict[str, pd.Series], name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for label, r in series.items():
        axes[0].plot(r.index, equity_curve(r.values), label=label)
        axes[1].plot(r.index, drawdown_series(r.values), label=label)
    axes[0].set_ylabel("Equity (start=1)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].set_ylabel("Drawdown"); axes[1].grid(alpha=0.3)
    fig.tight_layout(); out = FIG / f"{name}.png"; fig.savefig(out, dpi=110); plt.close(fig)
    return out

def weights_heatmap(weights: np.ndarray, tickers: list[str], name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(weights.T, aspect="auto", cmap="viridis", vmin=0, vmax=max(0.35, weights.max()))
    ax.set_yticks(range(len(tickers) + 1)); ax.set_yticklabels(list(tickers) + ["CASH"], fontsize=8)
    ax.set_xlabel("Test days"); fig.colorbar(im, ax=ax); fig.tight_layout()
    out = FIG / f"{name}.png"; fig.savefig(out, dpi=110); plt.close(fig)
    return out
