"""Price download (yfinance, adjusted) with on-disk cache. No back-fill."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

def download_prices(tickers: list[str], start: str, end: str, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (close, volume) wide frames indexed by trading date."""
    RAW.mkdir(parents=True, exist_ok=True)
    cpath, vpath = RAW / "close.csv", RAW / "volume.csv"
    if cpath.exists() and vpath.exists() and not force:
        close = pd.read_csv(cpath, index_col=0, parse_dates=True)
        vol = pd.read_csv(vpath, index_col=0, parse_dates=True)
        if list(close.columns) == tickers and close.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=5):
            return close, vol
    import yfinance as yf
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, group_by="column")
    close = df["Close"][tickers].copy()
    vol = df["Volume"][tickers].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    vol.index = close.index
    close.to_csv(cpath); vol.to_csv(vpath)
    return close, vol

def clean_prices(close: pd.DataFrame, volume: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Bounded forward-fill only (max 5 days); report missing rates. Never back-fill."""
    report = {"missing_rate_before": close.isna().mean().round(4).to_dict(),
              "rows": int(len(close)), "start": str(close.index.min().date()), "end": str(close.index.max().date())}
    close = close.ffill(limit=5)
    volume = volume.ffill(limit=5).fillna(0.0)
    report["missing_rate_after_ffill5"] = close.isna().mean().round(4).to_dict()
    # drop rows still containing NaN (early listing gaps) — dropping, not filling with future data
    before = len(close); close = close.dropna(); volume = volume.loc[close.index]
    report["rows_dropped_nan"] = int(before - len(close))
    return close, volume, report

def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change().dropna()
