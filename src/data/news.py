"""News store. Historical corpus is unavailable in this build (DECISIONS D3);
the schema, next-tradable-day alignment and FinBERT interface are implemented
and tested so a real corpus (FNSPID / API export) drops in without code changes.
"""
from __future__ import annotations
import pandas as pd

def align_to_next_tradable(news: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Map each headline to the first trading day *strictly after* its timestamp
    when published after the close, else that day. Conservative: after 16:00 ET
    or on non-trading days -> next trading day. Prevents same-day look-ahead."""
    if news.empty: return news.assign(trading_day=pd.Series(dtype="datetime64[ns]"))
    ts = pd.to_datetime(news["timestamp"])
    days = pd.DatetimeIndex(trading_days).normalize()
    out_days = []
    for t in ts:
        d = t.normalize()
        pos = days.searchsorted(d)
        if t.hour >= 16 or pos >= len(days) or days[pos] != d:
            pos = pos if (pos < len(days) and days[min(pos, len(days)-1)] > d) else pos + 1
            out_days.append(days[min(pos, len(days)-1)] if pos < len(days) else pd.NaT)
        else:
            out_days.append(d)
    return news.assign(trading_day=out_days)
