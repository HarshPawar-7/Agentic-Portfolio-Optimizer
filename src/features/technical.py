"""Technical indicators — pure pandas, every feature at day t uses data <= t."""
from __future__ import annotations
import numpy as np
import pandas as pd

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / (dn + 1e-12))

def technical_features(close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return {feature_name: wide frame (dates x tickers)}."""
    logp = np.log(close)
    feats: dict[str, pd.DataFrame] = {}
    feats["ret_1"] = logp.diff(1)
    feats["ret_5"] = logp.diff(5)
    feats["ret_21"] = logp.diff(21)
    feats["sma_ratio_20"] = close / close.rolling(20).mean() - 1
    feats["sma_ratio_50"] = close / close.rolling(50).mean() - 1
    feats["ema_ratio_12"] = close / close.ewm(span=12, adjust=False).mean() - 1
    ema12 = close.ewm(span=12, adjust=False).mean(); ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    feats["macd"] = macd / close
    feats["rsi_14"] = close.apply(_rsi) / 100.0
    mid = close.rolling(20).mean(); sd = close.rolling(20).std()
    feats["boll_pct_b"] = (close - (mid - 2*sd)) / (4*sd + 1e-12)
    tr = (close - close.shift(1)).abs()  # close-to-close ATR proxy (OHLC not needed for ratio form)
    feats["atr_ratio"] = tr.rolling(14).mean() / close
    feats["vol_20"] = feats["ret_1"].rolling(20).std()
    feats["volume_ratio"] = volume / (volume.rolling(20).mean() + 1e-9)
    return feats
