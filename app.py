"""PortfolioAI — friendly end-user frontend for the Multi-Signal DRL Portfolio project.

Run:  streamlit run frontend/app.py        (from the project root)
Two markets: US (DJIA large caps) and India (NSE large caps). Everything is
computed live from the project's own backtester, trained checkpoints and saved
experiment results. Research/educational tool — not financial advice.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not (ROOT / "src").exists() and (ROOT.parent / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import streamlit as st
import yaml

from src.utils.config import load_config
from src.evaluation.backtest import run_backtest
from src.evaluation.metrics import summarize, equity_curve, drawdown_series
from src.baselines import buy_hold, equal_weight, mvo

st.set_page_config(page_title="PortfolioAI — Smart Portfolio Simulator", page_icon="📈", layout="wide")

# ------------------------------------------------------------------ markets
US_CFG = load_config("data.yaml")
IN_CFG = yaml.safe_load(open(ROOT / "configs/india.yaml"))

def _load_npz_returns(proc_dir: Path) -> pd.DataFrame:
    z = np.load(proc_dir / "returns.npz")
    return pd.DataFrame(z["values"], index=pd.to_datetime(z["dates"]), columns=list(z["tickers"]))

MARKETS = {
    "🇺🇸 United States": dict(
        key="US", symbol="$", cfg=US_CFG, proc=ROOT / "data/processed",
        tickers=US_CFG["universe"], rf=US_CFG["risk_free_annual"],
        e1="e1_main.csv", runs_prefix="pilot", market_name="US stocks (10 large caps)",
        note="Signals: technical + company fundamentals from SEC filings + sentiment slots."),
    "🇮🇳 India": dict(
        key="IN", symbol="₹", cfg=IN_CFG, proc=ROOT / "data/processed_in",
        tickers=IN_CFG["universe"], rf=IN_CFG["risk_free_annual"],
        e1="in_e1_main.csv", runs_prefix="in_pilot", market_name="Indian stocks (10 NIFTY large caps, NSE)",
        note="Signals: technical (price-based). Company fundamentals are not included for India yet — see Help & About."),
}
RESULTS = ROOT / "experiments" / "results"
FIGS = ROOT / "reports" / "figures"

def disp(ticker: str) -> str:
    return ticker.replace(".NS", "")

def money(x: float, symbol: str) -> str:
    """Format money; Indian digit grouping (lakh/crore style) for ₹."""
    neg = x < 0; x = abs(x)
    if symbol == "₹":
        return ("-" if neg else "") + "₹" + _indian_group(x)
    return ("-" if neg else "") + f"${x:,.0f}"

def _indian_group(x: float) -> str:
    n = int(round(x)); s = str(n)
    if len(s) <= 3: return s
    last3, rest = s[-3:], s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:]); rest = rest[:-2]
    if rest: parts.insert(0, rest)
    return ",".join(parts + [last3])

@st.cache_data
def get_returns(market_key: str) -> pd.DataFrame:
    m = [v for v in MARKETS.values() if v["key"] == market_key][0]
    return _load_npz_returns(m["proc"])

@st.cache_data
def get_csv(name: str) -> pd.DataFrame:
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_resource
def get_model(market_key: str, algo: str):
    from stable_baselines3 import PPO, A2C, SAC
    m = [v for v in MARKETS.values() if v["key"] == market_key][0]
    cls = {"PPO": PPO, "A2C": A2C, "SAC": SAC}[algo]
    return cls.load(str(ROOT / f"experiments/runs/{m['runs_prefix']}_{algo}_seed0/model"))

def split_arrays_market(m: dict, group: str, split: str):
    feats = np.load(m["proc"] / f"features_{group.replace('+','_')}.npy")
    rets = get_returns(m["key"])
    lo, hi = [pd.Timestamp(x) for x in m["cfg"]["splits"][split]]
    idx = np.where((rets.index >= lo) & (rets.index <= hi))[0]
    sl = slice(int(idx.min()), int(idx.max()) + 1)
    return feats[sl], rets.values[sl], rets.index[sl]

def env_cfg(cost_bps: float) -> dict:
    cfg = load_config("env.yaml"); cfg["cost_bps"] = float(cost_bps)
    cfg["lookback"] = load_config("features.yaml")["lookback"]
    return cfg

# ------------------------------------------------------------------ runners
def run_baseline(name: str, rets: pd.DataFrame, full: pd.DataFrame, kappa: float):
    lo, hi = str(rets.index.min().date()), str(rets.index.max().date())
    if name == "Buy and Hold":
        tw = buy_hold.target_weights(rets)
    elif name == "Equal Weight (monthly)":
        tw = equal_weight.target_weights(rets, "monthly")
    elif name == "Equal Weight (daily)":
        tw = equal_weight.target_weights(rets, "daily")
    elif name == "Smart Optimizer (MVO)":
        tw = mvo.target_weights_for_window(full, lo, hi)
    else:
        raise ValueError(name)
    return run_backtest(rets, tw, kappa_bps=kappa)

def run_custom(weights_arr: np.ndarray, tickers: list, rebalanced: bool, rets: pd.DataFrame, kappa: float):
    w = np.asarray(weights_arr, dtype=float)
    if w.sum() <= 0: w = np.full(len(tickers), 1.0 / len(tickers))
    w = w / w.sum()
    if rebalanced:
        base = equal_weight.target_weights(rets, "monthly")
        tw = pd.DataFrame(np.tile(w, (len(base), 1)), index=base.index, columns=tickers)
    else:
        tw = pd.DataFrame([w], index=[rets.index[0]], columns=tickers)
    return run_backtest(rets, tw, kappa_bps=kappa)

def run_rl(m: dict, algo: str, kappa: float):
    from src.agents.train import evaluate_policy
    feats, rets_arr, dates = split_arrays_market(m, "T+F+N+S", "test")
    ev = evaluate_policy(get_model(m["key"], algo), feats, rets_arr, env_cfg(kappa))
    lookback = load_config("features.yaml")["lookback"]
    idx = dates[lookback:][: len(ev["returns"])]
    return {"returns": pd.Series(ev["returns"], index=idx),
            "turnover": pd.Series(ev["turnover"], index=idx),
            "costs": pd.Series(ev["costs"], index=idx), "weights": ev["weights"]}

def compute_summary(m: dict, res: dict, capital: float):
    """Shared metric + equity computation for the Simulator and Compare pages."""
    rets = res["returns"]; full = get_returns(m["key"])
    bench = full.loc[rets.index].mean(axis=1).values
    met = summarize(rets.values, res["turnover"].values if "turnover" in res else None,
                    res["costs"].values if "costs" in res else None, rf_annual=m["rf"],
                    benchmark=bench[-len(rets):] if len(bench) >= len(rets) else None)
    equity = pd.Series(equity_curve(rets.values) * capital, index=rets.index, name="Portfolio value")
    return met, equity

def run_benchmark(m: dict, rets: pd.DataFrame, full: pd.DataFrame, kind: str, kappa: float):
    """Run a named classic benchmark over exactly the strategy's return window."""
    kind = "Buy and Hold" if kind == "Buy and Hold" else "Equal Weight (monthly)"
    return run_baseline(kind, rets, full, kappa)

def benchmark_label(kind: str) -> str:
    return "Buy & Hold" if kind == "Buy and Hold" else "Equal Split"

def simulation_export(rets: pd.Series, equity: pd.Series, bench_rets: pd.Series,
                      bench_equity: pd.Series) -> pd.DataFrame:
    """Build an aligned daily export for a strategy and its benchmark."""
    export = pd.DataFrame({
        "strategy_return": rets,
        "strategy_value": equity,
        "strategy_drawdown": drawdown_series(rets.values),
        "benchmark_return": bench_rets,
        "benchmark_value": bench_equity,
        "benchmark_drawdown": drawdown_series(bench_rets.values),
        "active_return": rets - bench_rets,
    }, index=rets.index)
    export.index.name = "date"
    return export

def make_pdf(m: dict, label: str, capital: float, kappa_txt: str, met: dict, equity: pd.Series) -> bytes:
    """One-page PDF report using only matplotlib (already a frontend dependency)."""
    clean = label.encode("ascii", "ignore").decode().strip()
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 11))
        axes[0].axis("off")
        def asc(s: str) -> str:  # PDF uses a basic font — strip emoji/symbols like ₹ to 'Rs' text
            return s.replace("₹", "Rs ").encode("ascii", "ignore").decode()
        lines = [f"PortfolioAI report - {clean}", f"Market: {asc(m['market_name'])}",
                 f"Starting amount: {asc(money(capital, m['symbol']))}    Trading fee: {kappa_txt} bps",
                 f"Final value: {asc(money(float(equity.iloc[-1]), m['symbol']))}    Period: {equity.index.min().date()} to {equity.index.max().date()}",
                 ""] + [f"{asc(str(k))}: {v:.4f}" for k, v in met.items()] + [
                 "", "Research/educational tool. Backtests do not guarantee future performance; not financial advice."]
        axes[0].text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace")
        axes[1].plot(equity.index, equity.values); axes[1].set_ylabel("Portfolio value"); axes[1].grid(alpha=0.3)
        axes[1].set_title("Equity curve")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    return buf.getvalue()

def sharpe_verdict(s: float) -> str:
    if s >= 1.0: return "🟢 Strong — earned well for the risk taken"
    if s >= 0.5: return "🟡 Decent — okay reward for the risk"
    if s >= 0: return "🟠 Weak — low reward for the risk taken"
    return "🔴 Negative — lost money after adjusting for risk"

def show_result(m: dict, res: dict, capital: float, label: str, kappa: float = 5.0,
                benchmark_kind: str = "Equal Weight (monthly)",
                benchmark_result: dict | None = None):
    sym = m["symbol"]; rets = res["returns"]
    full = get_returns(m["key"])
    if benchmark_result is None:
        benchmark_res = run_baseline(benchmark_kind, full.loc[rets.index], full, kappa)
        bench_rets = benchmark_res["returns"].reindex(rets.index).fillna(0.0)
    else:
        bench_rets = benchmark_result["returns"].reindex(rets.index).fillna(0.0)
    met = summarize(rets.values, res["turnover"].values if "turnover" in res else None,
                    res["costs"].values if "costs" in res else None, rf_annual=m["rf"],
                    benchmark=bench_rets.values)
    equity = pd.Series(equity_curve(rets.values) * capital, index=rets.index, name="Portfolio value")
    bench_equity = pd.Series(equity_curve(bench_rets.values) * capital, index=bench_rets.index,
                             name=benchmark_label(benchmark_kind))
    years = len(rets) / 252
    st.success(f"**In plain words:** {money(capital, sym)} became **{money(float(equity.iloc[-1]), sym)}** "
               f"over {years:.1f} years ({met['cumulative_return']:+.0%} in total). "
               f"Risk score (Sharpe): **{met['sharpe']:.2f}** — {sharpe_verdict(met['sharpe'])}. "
               f"The worst fall along the way was {abs(met['max_drawdown']):.0%}.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final value", money(float(equity.iloc[-1]), sym), f"{met['cumulative_return']:+.1%} total",
              help="What your starting amount grew to, after trading fees.")
    c2.metric("Return per year", f"{met['ann_return']:.1%}", help="Average yearly growth, smoothed over the whole period.")
    c3.metric("Sharpe ratio", f"{met['sharpe']:.2f}", help="Reward per unit of risk. Above 1 is strong, 0.5–1 is decent, below 0.5 is weak.")
    c4.metric("Biggest fall (max drawdown)", f"{met['max_drawdown']:.1%}", help="The worst peak-to-bottom drop your money would have suffered.")
    bench_name = benchmark_label(benchmark_kind)
    bench_met = summarize(bench_rets.values, rf_annual=m["rf"], benchmark=None)
    excess_return = met["cumulative_return"] - bench_met["cumulative_return"]
    st.subheader(f"📊 How it compares with {bench_name}")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric(f"{bench_name} final value", money(float(bench_equity.iloc[-1]), sym))
    b2.metric("Excess final value", money(float(equity.iloc[-1] - bench_equity.iloc[-1]), sym),
              f"{excess_return:+.1%} cumulative")
    b3.metric("Alpha per year", f"{met.get('alpha_ann', 0.0):+.1%}",
              help="Estimated annual return above what beta and the benchmark would explain.")
    b4.metric("Beta", f"{met.get('beta', 0.0):.2f}",
              help="Sensitivity to benchmark returns. 1.0 moves roughly like the benchmark; below 1.0 is less sensitive.")
    clean_label = label.encode("ascii", "ignore").decode().strip()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(equity.index, equity.values, label=clean_label)
    axes[0].plot(bench_equity.index, bench_equity.values, label=bench_name, linestyle="--", color="gray")
    axes[0].set_ylabel(f"Value ({sym})"); axes[0].grid(alpha=0.3); axes[0].set_title(clean_label); axes[0].legend()
    axes[1].fill_between(rets.index, drawdown_series(rets.values), 0, color="crimson", alpha=0.4)
    axes[1].plot(bench_rets.index, drawdown_series(bench_rets.values), color="gray",
                 linestyle="--", label=bench_name)
    axes[1].legend()
    axes[1].set_ylabel("Fall from peak"); axes[1].grid(alpha=0.3)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with st.expander("See all the detailed numbers"):
        detail = pd.DataFrame({k: [round(v, 4)] for k, v in met.items()}).T.rename(columns={0: "value"})
        st.dataframe(detail, width="stretch")
    report = (f"PortfolioAI simulation — {label} ({m['market_name']})\nStarting amount: {money(capital, sym)}\n"
              f"Benchmark: {bench_name}\nBenchmark final value: {money(float(bench_equity.iloc[-1]), sym)}\n"
              f"Excess final value: {money(float(equity.iloc[-1] - bench_equity.iloc[-1]), sym)}\n" +
              "\n".join(f"{k}: {v:.4f}" for k, v in met.items()) +
              "\n\nResearch/educational tool. Backtests do not guarantee future performance; not financial advice.")
    cc1, cc2, cc3 = st.columns(3)
    daily_results = simulation_export(rets, equity, bench_rets, bench_equity)
    cc1.download_button("⬇️ Download daily results (CSV)", daily_results.to_csv(),
                        file_name="simulation_comparison.csv")
    cc2.download_button("⬇️ Download report (.txt)", report, file_name="simulation_report.txt")
    kappa_txt = label.rsplit("@", 1)[-1].replace("bps fee", "").replace("bps", "").strip() if "@" in label else ""
    cc3.download_button("⬇️ Download report (PDF)", make_pdf(m, label, capital, kappa_txt, met, equity),
                        file_name="simulation_report.pdf", mime="application/pdf")
    st.session_state.setdefault("history", []).append(
        {"market": m["key"], "strategy": label, "final_value": round(float(equity.iloc[-1]), 2),
         "sharpe": round(met["sharpe"], 3), "max_dd": round(met["max_drawdown"], 4)})
    return met

STRATEGIES = {
    "⭐ Equal Split — monthly (simple & strong)": "Equal Weight (monthly)",
    "🧺 Buy & Hold (set and forget)": "Buy and Hold",
    "🔁 Equal Split — daily": "Equal Weight (daily)",
    "🧮 Smart Optimizer (math-based, MVO)": "Smart Optimizer (MVO)",
    "🤖 AI Agent — PPO": "RL:PPO",
    "🤖 AI Agent — A2C": "RL:A2C",
    "🤖 AI Agent — SAC": "RL:SAC",
    "🎨 My Own Mix (custom weights)": "Custom",
}

# ------------------------------------------------------------------ pages
def page_home(m: dict):
    st.title("📈 PortfolioAI")
    st.subheader("Smart investing strategies, tested honestly")
    st.write(f"Pick a strategy, tell us how much you'd invest, and see how it would have done on "
             f"**{m['market_name']}** from 2021 to 2024 — the years the AI was *never* trained on. "
             f"Trading fees are always included. No jargon, no hype: the simple strategy is still the one to beat.")
    s1, s2, s3 = st.columns(3)
    s1.info("**1️⃣ Pick a strategy**\n\nFrom set-and-forget to AI agents that rebalance daily.")
    s2.info("**2️⃣ Set your amount & fees**\n\nAny starting amount; fees from free to expensive broker.")
    s3.info("**3️⃣ See the honest result**\n\nGrowth, risk score and worst fall — in plain words.")
    e1 = get_csv(m["e1"])
    if not len(e1) and m["key"] == "IN":  # before India AI training lands, show its baselines table
        b = get_csv("in_baselines.csv")
        if len(b):
            b = b.rename(columns={"Unnamed: 0": "strategy"}).set_index("strategy")
            bb = b["sharpe"]
            c1, c2 = st.columns(2)
            c1.metric("Best classic strategy (India)", f"{ {'BuyHold':'Buy & Hold','EqualWeight':'Equal Split','MVO':'Smart Optimizer'}.get(bb.idxmax(), bb.idxmax())} — {bb.max():.2f}")
            c2.metric("Test period", "2021 – 2024")
            st.caption("India AI agents are still training — their results will appear here automatically.")
            st.dataframe(b[["ann_return", "sharpe", "max_drawdown", "ann_turnover"]].round(3), width="stretch")
    if len(e1):
        rl = e1[e1.seed >= 0].groupby("strategy")["sharpe"].mean()
        base = e1[e1.seed < 0].set_index("strategy")["sharpe"]
        names = {"BuyHold": "Buy & Hold", "EqualWeight": "Equal Split", "MVO": "Smart Optimizer"}
        c1, c2, c3 = st.columns(3)
        c1.metric("Best classic strategy", f"{names.get(base.idxmax(), base.idxmax())} — {base.max():.2f}",
                  help="Sharpe ratio of the best non-AI strategy on 2021–2024.")
        if len(rl):
            c2.metric("Best AI agent", f"{rl.idxmax()} — {rl.max():.2f}", help="Average Sharpe of the best AI agent across its runs.")
        c3.metric("Test period", "2021 – 2024")
        st.caption(m["note"])
        show = e1.copy()
        show["strategy"] = show["strategy"].replace(names)
        st.dataframe(show[["strategy", "seed", "ann_return", "sharpe", "max_drawdown", "ann_turnover"]].round(3), width="stretch")
    if m["key"] == "US":
        fig = FIGS / "e1_test_equity.png"
        if fig.exists(): st.image(str(fig), caption="How $1 would have grown, 2021–2024 (top) and the falls along the way (bottom)")
    with st.expander("📖 New to investing words? Tap here"):
        st.markdown("""
- **Sharpe ratio** — your reward per unit of risk. Above **1** is strong, **0.5–1** decent, below **0.5** weak.
- **Max drawdown (biggest fall)** — the worst drop from a peak. −15% means at the worst moment you were down 15%.
- **Turnover** — how much of the portfolio gets traded per year. More trading = more fees.
- **bps (basis points)** — fee units. 5 bps = 0.05% of the traded amount. 50 bps = 0.5%.
- **Equal Split** — divide money equally across all stocks and top it up regularly. Boring, and hard to beat.
""")
    if st.session_state.get("history"):
        st.subheader("🧾 Your simulations this visit")
        st.dataframe(pd.DataFrame(st.session_state["history"]), width="stretch")
    st.caption("Research/educational tool — not financial advice. Past (backtested) performance does not guarantee future results.")

def page_simulator(m: dict):
    st.title("🧪 Try a Strategy")
    st.write("Choose on the left, press the big button, and watch how your money would have grown.")
    full = get_returns(m["key"]); tickers = m["tickers"]
    with st.sidebar:
        st.header("Your simulation")
        strat_label = st.selectbox("Strategy", list(STRATEGIES.keys()))
        capital = st.number_input(f"Starting amount ({m['symbol']})", min_value=1_000, max_value=100_000_000, value=100_000, step=1_000)
        kappa = st.slider("Trading fee (bps)", 0, 50, 5,
                          help="Fee charged on each trade, in basis points. 5 bps ≈ a low-cost broker; 50 bps ≈ an expensive one. Watch what it does to the AI agents!")
        benchmark_kind = st.selectbox("Compare against", ["Equal Weight (monthly)", "Buy and Hold"])
        is_rl = STRATEGIES[strat_label].startswith("RL:")
        period = st.selectbox("Time period", ["Test years (2021–2024)", "COVID years (2019–2020)", "All years (2010–2024)"], disabled=is_rl)
        run = st.button("▶️ Run my simulation", type="primary")
    weights = None
    if STRATEGIES[strat_label] == "Custom":
        st.subheader("🎨 Your mix — slide to set % in each stock (we'll normalize to 100%)")
        p1, p2 = st.columns(2)
        if p1.button("⚖️ Reset to equal split"): st.session_state["preset"] = "equal"
        cols = st.columns(5); weights = []
        for i, t in enumerate(tickers):
            default = 10
            weights.append(cols[i % 5].slider(disp(t), 0, 100, default, key=f"w_{m['key']}_{t}"))
        rebalanced = st.checkbox("Rebalance my mix every month", value=True)
    else:
        rebalanced = True
    if is_rl:
        st.info("🤖 AI agents run on the **test years (2021–2024)** — years they never saw in training. "
                "Try raising the trading fee and re-running: one of them falls apart, and that's a real finding of this study.")
    if run:
        with st.spinner("Crunching 15 years of market data…"):
            kind = STRATEGIES[strat_label]
            if kind.startswith("RL:"):
                res = run_rl(m, kind.split(":")[1], float(kappa))
            else:
                lo, hi = {"Test years (2021–2024)": m["cfg"]["splits"]["test"], "COVID years (2019–2020)": m["cfg"]["splits"]["validation"],
                          "All years (2010–2024)": [m["cfg"]["start"], m["cfg"]["end"]]}[period]
                rets = full.loc[lo:hi]
                res = run_custom(np.array(weights, dtype=float), tickers, rebalanced, rets, float(kappa)) if kind == "Custom" \
                    else run_baseline(kind, rets, full, float(kappa))
            first_pos = full.index.get_indexer([res["returns"].index[0]])[0]
            last_pos = full.index.get_indexer([res["returns"].index[-1]])[0]
            benchmark_window = full.iloc[max(first_pos - 1, 0):last_pos + 1]
            benchmark_res = run_baseline(benchmark_kind, benchmark_window, full, float(kappa))
            show_result(m, res, float(capital), f"{strat_label} @ {kappa} bps fee",
                        kappa=float(kappa), benchmark_kind=benchmark_kind,
                        benchmark_result=benchmark_res)

COMPARE_STRATEGIES = {k: v for k, v in STRATEGIES.items() if v != "Custom"}
PERIODS = {"Test years (2021–2024)": "test", "COVID years (2019–2020)": "validation", "All years (2010–2024)": "full"}

def run_named(m: dict, kind: str, kappa: float, period_label: str):
    """Run one named (non-custom) strategy for Compare; RL always uses test years."""
    full = get_returns(m["key"])
    if kind.startswith("RL:"):
        return run_rl(m, kind.split(":")[1], kappa)
    p = PERIODS[period_label]
    if p == "full":
        rets = full.loc[m["cfg"]["start"]:m["cfg"]["end"]]
    else:
        lo, hi = m["cfg"]["splits"][p]; rets = full.loc[lo:hi]
    return run_baseline(kind, rets, full, kappa)

def page_compare(m: dict):
    st.title("⚖️ Compare Two Strategies")
    st.write("Same market, same starting amount, same fees, same backtester — so the only difference "
             "is the strategy itself. (AI agents always run on the test years, 2021–2024.)")
    labels = list(COMPARE_STRATEGIES.keys())
    with st.sidebar:
        st.header("Comparison setup")
        la = st.selectbox("Strategy A", labels, index=0)
        lb = st.selectbox("Strategy B", labels, index=4)
        capital = st.number_input(f"Starting amount ({m['symbol']})", min_value=1_000, max_value=100_000_000, value=100_000, step=1_000, key="cmp_cap")
        kappa = st.slider("Trading fee (bps)", 0, 50, 5, key="cmp_fee")
        period = st.selectbox("Time period", list(PERIODS.keys()), key="cmp_period")
        run = st.button("▶️ Run comparison", type="primary")
    if COMPARE_STRATEGIES[la].startswith("RL:") or COMPARE_STRATEGIES[lb].startswith("RL:"):
        st.caption("Note: an AI agent in the pair runs on the test years only — so a mixed pair is like-for-like on the test years.")
    if run:
        if la == lb:
            st.warning("Pick two different strategies to compare.")
            return
        with st.spinner("Running both backtests…"):
            res_a = run_named(m, COMPARE_STRATEGIES[la], float(kappa), period)
            res_b = run_named(m, COMPARE_STRATEGIES[lb], float(kappa), period)
            met_a, eq_a = compute_summary(m, res_a, float(capital))
            met_b, eq_b = compute_summary(m, res_b, float(capital))
        st.success(f"**{la}**: {money(float(capital), m['symbol'])} → **{money(float(eq_a.iloc[-1]), m['symbol'])}** (Sharpe {met_a['sharpe']:.2f})  \n"
                   f"**{lb}**: {money(float(capital), m['symbol'])} → **{money(float(eq_b.iloc[-1]), m['symbol'])}** (Sharpe {met_b['sharpe']:.2f})")
        table = pd.DataFrame({la: met_a, lb: met_b}).round(4)
        table.loc["final_value"] = [float(eq_a.iloc[-1]), float(eq_b.iloc[-1])]
        st.dataframe(table, width="stretch")
        c1, c2, c3 = st.columns(3)
        sharpe_gap = abs(met_a["sharpe"] - met_b["sharpe"])
        c1.metric("🏆 Better risk score (Sharpe)", la if met_a["sharpe"] >= met_b["sharpe"] else lb,
                  f"{sharpe_gap:.2f} higher")
        value_gap = float(eq_a.iloc[-1] - eq_b.iloc[-1])
        c2.metric("🏆 More money at the end", la if value_gap >= 0 else lb,
                  f"{money(abs(value_gap), m['symbol'])} advantage")
        c3.metric("🏆 Smaller worst fall", la if met_a["max_drawdown"] >= met_b["max_drawdown"] else lb,
                  f"{max(met_a['max_drawdown'], met_b['max_drawdown']):.1%}")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(eq_a.index, eq_a.values, label=la.encode("ascii", "ignore").decode())
        ax.plot(eq_b.index, eq_b.values, label=lb.encode("ascii", "ignore").decode())
        ax.set_ylabel(f"Value ({m['symbol']})"); ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        combined = pd.DataFrame({la: eq_a, lb: eq_b})
        cc1, cc2 = st.columns(2)
        cc1.download_button("⬇️ Download comparison (CSV)", combined.to_csv(), file_name="comparison_equity.csv")
        cc2.download_button("⬇️ Download comparison (PDF)",
                            make_pdf(m, f"{la} vs {lb}", float(capital), str(kappa),
                                     {f"{la} sharpe": met_a["sharpe"], f"{lb} sharpe": met_b["sharpe"],
                                      f"{la} final": float(eq_a.iloc[-1]), f"{lb} final": float(eq_b.iloc[-1])}, eq_a),
                            file_name="comparison_report.pdf", mime="application/pdf")

def page_results(m: dict):
    st.title("📊 Research Results")
    st.write("The study's actual saved results — nothing is re-made for display.")
    if m["key"] == "IN":
        e1 = get_csv("in_e1_main.csv")
        if len(e1):
            st.subheader("India — main comparison (test years 2021–2024, seed 0 for AI agents)")
            st.dataframe(e1.round(3), width="stretch")
            st.bar_chart(e1.assign(label=e1.strategy + " s" + e1.seed.astype(str)).set_index("label")["sharpe"])
        st.caption("India note: fundamentals are not included yet (no point-in-time Indian filings source wired in), "
                   "so the AI agents here use price-based signals. US results below are the full study.")
        st.divider(); st.subheader("US study (full experiments)")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Main comparison", "Signal test", "Reward test", "Fee test", "Market moods"])
    with tab1:
        e1 = get_csv("e1_main.csv"); st.dataframe(e1.round(3), width="stretch")
        if len(e1): st.bar_chart(e1.assign(label=e1.strategy + " s" + e1.seed.astype(str)).set_index("label")["sharpe"])
    with tab2:
        e2 = get_csv("e2_ablation.csv"); st.dataframe(e2.round(3), width="stretch")
        if len(e2): st.bar_chart(e2.set_index("group")["sharpe"])
        st.caption("Adding company fundamentals (T+F) helped a little. Sentiment/news slots were empty in this build (no historical news data), so treat those rows as pipeline checks.")
    with tab3:
        e3 = get_csv("e3_reward.csv"); st.dataframe(e3.round(3), width="stretch")
        if len(e3): st.bar_chart(e3.set_index("reward")["sharpe"])
    with tab4:
        e4 = get_csv("e4_costs.csv"); st.dataframe(e4.round(3), width="stretch")
        if len(e4): st.line_chart(e4.pivot(index="kappa_bps", columns="strategy", values="sharpe"))
        st.caption("Fees hurt heavy traders. At 50 bps the PPO agent's score goes negative; Equal Split stays strong at every fee level.")
    with tab5:
        e6 = get_csv("e6_regimes.csv"); st.dataframe(e6.round(3), width="stretch")
        st.caption("In the 2022 bear market the math-based optimizer was the only strategy that made money.")

def page_about(m: dict):
    st.title("❓ Help & About")
    st.markdown("""
**What is this?** PortfolioAI tests investing strategies — including AI agents (PPO, A2C, SAC) that
learn how to split money across stocks — against simple classics, on real market history, with fees on.

**How the AI was trained (fairly!)** It practised on 2010–2018, was tuned on 2019–2020, and is graded
only on 2021–2024, which it never saw. Every strategy uses the same data, fees and rules, and an
independent unit test proves the AI's playground and the grading backtester agree exactly.

**The two markets**
- 🇺🇸 **US:** 10 large caps (Apple, Microsoft, JPMorgan…). Signals include company fundamentals taken
  from SEC filings *by the date they were filed*, so nothing leaks from the future.
- 🇮🇳 **India:** 10 NSE large caps (Reliance, TCS, HDFC Bank…). Price-based signals for now —
  point-in-time Indian fundamentals aren't wired in yet, and the app says so wherever it matters.
  Sharpe ratios for India use a 6.5% risk-free rate (roughly the T-bill average).

**Honest limitations**
- The AI's training was pilot-sized, so treat results as a solid first study, not the final word.
- India AI results use one training run per agent (the US study uses three for PPO/A2C).
- Stock lists are today's large caps (survivorship bias) and there's a single test window.

> **Disclaimer:** PortfolioAI is a research and educational tool. Nothing here is financial advice,
> and backtested results do not guarantee future performance.
""")

# ------------------------------------------------------------------ shell
market_label = st.sidebar.radio("🌍 Choose your market", list(MARKETS.keys()))
M = MARKETS[market_label]
st.sidebar.caption(f"Now showing: **{M['market_name']}**")
PAGES = {"🏠 Home": page_home, "🧪 Try a Strategy": page_simulator, "⚖️ Compare": page_compare, "📊 Research Results": page_results, "❓ Help & About": page_about}
choice = st.sidebar.radio("PortfolioAI", list(PAGES.keys()))
st.sidebar.caption("Research/educational tool — not financial advice.")
PAGES[choice](M)
