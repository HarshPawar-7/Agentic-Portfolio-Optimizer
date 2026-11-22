# PortfolioAI — User Guide

End-user frontend for the Multi-Signal DRL Portfolio Optimization project.
Everything is computed live from the project's real backtester, trained RL
checkpoints and saved experiment results.

## Run it
**One click (after first setup):** `run.sh` (Mac/Linux) or `run.bat` (Windows).
**Manual:**
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip
.venv/bin/streamlit run app.py                                       # Windows: .venv\Scripts\streamlit
```
Then open http://localhost:8501 in your browser.

From the research repo instead: `streamlit run frontend/app.py` (deps: `frontend/requirements-app.txt`).

## First: pick your market
The sidebar starts with **🌍 Choose your market** — 🇺🇸 United States (10 large caps,
$ amounts) or 🇮🇳 India (10 NSE large caps — Reliance, TCS, HDFC Bank…, ₹ amounts in
Indian digit format, e.g. ₹1,85,070). Every page and simulation follows your choice.

## The five pages (plain-language by design)
- **🏠 Home** — a 3-step welcome, headline results (best classic vs best AI), the
  comparison table, a tap-to-open **glossary** (Sharpe, drawdown, turnover, bps in one
  line each), and your simulation history for the visit.
- **🧪 Try a Strategy** — the product core. Friendly strategy names (⭐ Equal Split,
  🧺 Buy & Hold, 🧮 Smart Optimizer, 🤖 AI Agents PPO/A2C/SAC, 🎨 My Own Mix with
  sliders), a starting amount, and a **trading-fee slider (0–50 bps)**. Every result
  opens with a **plain-words summary** ("₹1,00,000 became ₹2,16,940 over 3.9 years…")
  and a traffic-light risk verdict, then charts, full numbers, and downloads
  (CSV, text report, and **PDF report** — generated with matplotlib, no extra deps).
  Try this: run **PPO at 5 bps, then at 50 bps** — its Sharpe collapses (turnover),
  while Equal Split barely moves. That cost fragility is the study's main finding,
  in both markets.
- **⚖️ Compare** — pick any two strategies and run them on the same amount, fee and
  period on the same backtester: side-by-side metrics, a combined growth chart,
  winner callouts (risk score / final value / worst fall), and downloadable
  comparison CSV + PDF. An AI agent in a pair always runs on the test years
  (2021–2024), so a mixed pair is like-for-like on the test years.
- **📊 Research Results** — the project's saved experiment tables (main comparison,
  signal test, reward test, fee test, market moods) with charts. India shows its own
  main comparison at the top.
- **❓ Help & About** — how the AI was trained fairly, what each market includes,
  and the limitations, in plain language.

## India — what's real and what's not (yet)
India prices and price-based signals are real (NSE via Yahoo Finance, 2010–2024,
3,699 trading days, all 10 stocks complete). India AI agents were trained the same
way (train 2010–18, tune 2019–20, test 2021–24, seed 0). **Company fundamentals are
not included for India yet** — no point-in-time Indian filings source is wired in —
and the app says so on the Home and Help pages. India Sharpe ratios use a 6.5%
risk-free rate (approx. T-bill average).

## Notes
- RL agents run on the test period 2021–2024 only — the years they were never trained
  or tuned on. Changing the cost slider stress-tests the trained policy.
- Data snapshot included: daily returns + feature stores for both markets
  (2010–2024, 10 stocks each) and the seed-0 checkpoint of each RL agent per market.
  To retrain or extend, use the full research repo.
- **Disclaimer:** research/educational tool. Not financial advice; backtests do not
  guarantee future performance.
