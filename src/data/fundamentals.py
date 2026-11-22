"""Point-in-time fundamentals from SEC EDGAR companyfacts.

Every observation is keyed to its EDGAR `filed` date (release date), never to
the fiscal period end — this is the anti-leakage rule in SPEC §5.4.
"""
from __future__ import annotations
import json, os, time, urllib.request
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "edgar"
CIK = {"AAPL":320193,"MSFT":789019,"JPM":19617,"XOM":34088,"WMT":104169,"PG":80424,
       "JNJ":200406,"HD":354950,"V":1403161,"UNH":731766}
CONCEPTS = {  # friendly name -> us-gaap concept (first available wins)
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
}
FLOW = {"revenue","net_income","gross_profit","operating_income","cfo"}  # duration concepts: keep quarterly-ish durations

def _fetch(ticker: str) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / f"{ticker}.json"
    if p.exists():
        return json.loads(p.read_text())
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{CIK[ticker]:010d}.json"
    req = urllib.request.Request(url, headers={"User-Agent": os.getenv("EDGAR_USER_AGENT","drl-portfolio research research@example.com")})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    p.write_text(json.dumps(data)); time.sleep(0.15)  # EDGAR fair-use rate
    return data

def quarterly_facts(ticker: str) -> pd.DataFrame:
    """Long frame: columns [filing_date, period_end, concept, value]."""
    facts = _fetch(ticker).get("facts",{}).get("us-gaap",{})
    rows = []
    for friendly, candidates in CONCEPTS.items():
        # merge ALL candidate concepts (names changed over time, e.g. revenue
        # pre/post ASC-606); earliest candidate in the list wins per period.
        cand_rows = []
        for rank, cand in enumerate(candidates):
            if cand not in facts: continue
            for unit, entries in facts[cand]["units"].items():
                if unit not in ("USD","USD/shares"): continue
                for e in entries:
                    if "filed" not in e or "val" not in e: continue
                    if friendly in FLOW:
                        dur = (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days if "start" in e else 0
                        if not (60 <= dur <= 120): continue  # quarterly duration only
                    cand_rows.append({"filing_date": e["filed"], "period_end": e["end"],
                                      "concept": friendly, "value": float(e["val"]), "form": e.get("form",""), "_rank": rank})
        if cand_rows:
            cr = pd.DataFrame(cand_rows).sort_values("_rank").drop_duplicates(["period_end","filing_date"], keep="first")
            rows.extend(cr.drop(columns=["_rank"]).to_dict("records"))
    df = pd.DataFrame(rows)
    if df.empty: return df
    df["filing_date"] = pd.to_datetime(df["filing_date"]); df["period_end"] = pd.to_datetime(df["period_end"])
    # EDGAR restatements: for the same period+concept keep the *earliest* filing (what investors first saw)
    df = df.sort_values("filing_date").drop_duplicates(["period_end","concept"], keep="first")
    return df

def build_fundamental_panel(tickers: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Wide point-in-time ratios per ticker, forward-filled *from filing dates* onto trading dates.

    Ratios: roe, roa, net_margin, gross_margin, debt_to_equity (liab/equity),
    revenue_growth_yoy, equity_ratio. Returns MultiIndex-column frame (ticker, ratio).
    """
    panels = {}
    for t in tickers:
        q = quarterly_facts(t)
        if q.empty: continue
        wide = q.pivot_table(index="filing_date", columns="concept", values="value").sort_index()
        # trailing-twelve-month for flow concepts (sum of last 4 quarters as filed)
        for c in [c for c in wide.columns if c in FLOW]:
            wide[c+"_ttm"] = wide[c].rolling(4, min_periods=1).sum()
        r = pd.DataFrame(index=wide.index)
        eps = 1e-9
        if "net_income_ttm" in wide and "equity" in wide: r["roe"] = wide["net_income_ttm"]/(wide["equity"].abs()+eps)
        if "net_income_ttm" in wide and "assets" in wide: r["roa"] = wide["net_income_ttm"]/(wide["assets"]+eps)
        if "net_income_ttm" in wide and "revenue_ttm" in wide: r["net_margin"] = wide["net_income_ttm"]/(wide["revenue_ttm"].abs()+eps)
        if "gross_profit_ttm" in wide and "revenue_ttm" in wide: r["gross_margin"] = wide["gross_profit_ttm"]/(wide["revenue_ttm"].abs()+eps)
        if "liabilities" in wide and "equity" in wide: r["debt_to_equity"] = wide["liabilities"]/(wide["equity"].abs()+eps)
        if "revenue_ttm" in wide: r["revenue_growth"] = wide["revenue_ttm"].pct_change(4)
        if "equity" in wide and "assets" in wide: r["equity_ratio"] = wide["equity"]/(wide["assets"]+eps)
        # align to trading dates: value becomes known only on filing_date → reindex ffill
        r = r.reindex(r.index.union(dates)).sort_index().ffill().reindex(dates)
        panels[t] = r
    if not panels: return pd.DataFrame(index=dates)
    out = pd.concat(panels, axis=1)
    out.columns = pd.MultiIndex.from_tuples(out.columns, names=["ticker","ratio"])
    return out
