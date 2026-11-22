"""Sentiment: FinBERT when transformers+headlines are available, else a small
transparent financial lexicon (for pipeline tests), else neutral+mask (live build, D3).
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

POS = {"beat","beats","surge","surged","growth","profit","profits","upgrade","record","strong","gain","gains","rally","outperform","raises","raised"}
NEG = {"miss","misses","fall","fell","drop","dropped","loss","losses","downgrade","weak","decline","declined","lawsuit","cut","cuts","warning","plunge"}

def lexicon_score(headline: str) -> float:
    toks = set(re.findall(r"[a-z]+", headline.lower()))
    p, n = len(toks & POS), len(toks & NEG)
    return 0.0 if p + n == 0 else (p - n) / (p + n)

def finbert_scores(headlines: list[str], batch_size: int = 32) -> np.ndarray:
    """FinBERT (ProsusAI/finbert) probabilities [pos, neg, neu]. Requires transformers+torch."""
    from transformers import pipeline  # lazy: optional dependency
    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)
    out = []
    for i in range(0, len(headlines), batch_size):
        for res in clf(headlines[i:i+batch_size]):
            d = {r["label"].lower(): r["score"] for r in res}
            out.append([d.get("positive",0.0), d.get("negative",0.0), d.get("neutral",0.0)])
    return np.array(out)

def daily_sentiment(news: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Aggregate aligned headlines to per-ticker daily features.
    Missing day -> net 0 and has_news 0 (SPEC: neutral + mask, never leakage)."""
    net = pd.DataFrame(0.0, index=dates, columns=tickers)
    cnt = pd.DataFrame(0.0, index=dates, columns=tickers)
    disp = pd.DataFrame(0.0, index=dates, columns=tickers)
    if news is not None and len(news) and "trading_day" in news:
        for (day, tic), g in news.groupby(["trading_day","ticker"]):
            if day in net.index and tic in net.columns:
                net.loc[day, tic] = g["sentiment"].mean(); cnt.loc[day, tic] = len(g); disp.loc[day, tic] = g["sentiment"].std() or 0.0
    has = (cnt > 0).astype(float)
    return {"sent_net": net, "sent_roll7": net.rolling(7, min_periods=1).mean(),
            "sent_momentum": net - net.rolling(7, min_periods=1).mean().shift(1).fillna(0.0),
            "sent_dispersion": disp, "news_count": cnt, "has_news": has}
