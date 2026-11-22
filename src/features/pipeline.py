"""Feature store builder.

Leakage rules enforced here:
- scalers (mean/std) fit on TRAIN rows only
- cross-sectional z-score for fundamentals uses only same-day cross-section
- clipping at +/- clip_sigma after scaling
- sentiment/news missing -> neutral values + has_news mask
Feature layout per asset (fixed order, saved in schema.json):
  technical (12) [+ fundamental (7)] [+ sentiment (5)] [+ news-PCA placeholder (4 zeros + count)]
News "embeddings" in this build: with no corpus (D3) the news group contributes
news_count + has_news + 4 zero embedding dims, masked — pipeline-compatible with
real PCA embeddings (fit on train only) when a corpus is supplied.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.fundamentals import build_fundamental_panel
from src.features.technical import technical_features
from src.features.sentiment import daily_sentiment

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"
FUND_RATIOS = ["roe","roa","net_margin","gross_margin","debt_to_equity","revenue_growth","equity_ratio"]
SENT_FEATS = ["sent_net","sent_roll7","sent_momentum","sent_dispersion","has_news"]
NEWS_FEATS = ["news_count","has_news","emb_0","emb_1","emb_2","emb_3"]

def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per date (uses only that date's cross-section)."""
    mu = df.mean(axis=1); sd = df.std(axis=1).replace(0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)

def build_store(close, volume, tickers, train_end: str, clip: float = 5.0, news: pd.DataFrame | None = None) -> dict:
    tech = technical_features(close, volume)
    dates = close.index
    fund_panel = build_fundamental_panel(tickers, dates)
    fund = {}
    for ratio in FUND_RATIOS:
        if (tickers[0], ratio) in [(c[0], c[1]) for c in fund_panel.columns] if len(fund_panel.columns) else False:
            pass
        try:
            f = fund_panel.xs(ratio, axis=1, level=1).reindex(columns=tickers)
        except Exception:
            f = pd.DataFrame(np.nan, index=dates, columns=tickers)
        fund[ratio] = _cs_zscore(f.ffill().fillna(0.0))
    sent = daily_sentiment(news, dates, tickers)
    newsf = {"news_count": np.log1p(sent["news_count"]), "has_news": sent["has_news"],
             **{f"emb_{i}": pd.DataFrame(0.0, index=dates, columns=tickers) for i in range(4)}}
    groups: dict[str, dict[str, pd.DataFrame]] = {
        "technical": tech, "fundamental": fund, "sentiment": {k: sent[k] for k in SENT_FEATS}, "news": newsf}
    # train-only scaling for technical & sentiment (fundamentals already cross-sectional)
    train_mask = dates <= pd.Timestamp(train_end)
    scaled: dict[str, dict[str, pd.DataFrame]] = {}
    scaler_stats = {}
    for gname, g in groups.items():
        scaled[gname] = {}
        for fname, frame in g.items():
            f = frame.replace([np.inf, -np.inf], np.nan)
            if gname in ("technical","sentiment"):
                mu = float(np.nanmean(f.values[train_mask])); sd = float(np.nanstd(f.values[train_mask])) or 1.0
                scaler_stats[f"{gname}.{fname}"] = {"mean": mu, "std": sd, "fit": "train_only"}
                f = (f - mu) / sd
            scaled[gname][fname] = f.clip(-clip, clip).fillna(0.0)
    return {"groups": scaled, "scaler_stats": scaler_stats, "dates": dates}

def group_matrix(store: dict, group: str, modality_map: dict) -> tuple[np.ndarray, list[str]]:
    """Assemble (dates, assets, features) float32 array for a feature group."""
    names: list[str] = []; frames = []
    for modality in modality_map[group]:
        for fname, frame in store["groups"][modality].items():
            names.append(f"{modality}:{fname}"); frames.append(frame.values)
    arr = np.stack(frames, axis=2)  # dates x tickers x features (frames are dates x tickers)
    return arr.astype(np.float32), names

def save_store(store, matrices: dict[str, tuple[np.ndarray, list[str]]], returns: pd.DataFrame):
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROC / "returns.npz", values=returns.values, dates=returns.index.values.astype(str), tickers=list(returns.columns))
    schema = {"scaler_stats": store["scaler_stats"], "groups": {}}
    for g, (arr, names) in matrices.items():
        np.save(PROC / f"features_{g.replace('+','_')}.npy", arr)
        schema["groups"][g] = {"shape": list(arr.shape), "features": names}
    (PROC / "schema.json").write_text(json.dumps(schema, indent=1))
    return schema
