# Multi-Signal DRL Portfolio Optimization

A reproducible research system in which **PPO, A2C and SAC** agents learn
dynamic allocation policies from **technical + fundamental (SEC EDGAR,
point-in-time) + news/sentiment** signals, benchmarked against **Buy and Hold,
Equal Weight and Mean-Variance Optimization** on return, risk-adjusted
performance, drawdown and transaction costs — with ablations and statistical
tests. Full specification: `SPEC.md`. Deviations and defaults: `DECISIONS.md`.
Running log: `PROGRESS.md`.

> **Disclaimer:** This project is for research and educational purposes.
> Backtested results do not guarantee future performance and do not
> constitute financial advice.

## Install & quickstart
```bash
make setup        # venv + pinned deps (CPU torch is enough for the pilot)
make test         # 17 unit/leakage/replay tests
make data         # prices (yfinance) + EDGAR fundamentals -> reports/data_report.md
make features     # feature store -> data/processed/ + reports/feature_report.md
make baselines    # -> reports/baselines.md (+ figure)
make train        # smoke: 10k steps x PPO/A2C/SAC
.venv/bin/python scripts/run_training.py --steps 30000 --seeds 3   # pilot E1 runs
make experiments  # E1-E4, E6 -> experiments/results/*.csv + figures
make evaluate     # -> reports/final_report.md (generated only from real result files)
```

## Repo map
`configs/` YAML for data/features/env/algorithms · `src/data` prices (yfinance),
fundamentals (EDGAR, filing-date keyed), news alignment · `src/features`
technical indicators, cross-sectional fundamentals, FinBERT/lexicon sentiment,
train-only scalers · `src/envs` `PortfolioEnv` (Gymnasium), shared cost model,
reward variants · `src/agents` SB3 training + Optuna spaces · `src/baselines`
Buy&Hold / Equal Weight / MVO (Ledoit–Wolf, SLSQP) · `src/evaluation` shared
backtester, metrics, block-bootstrap & deflated-Sharpe stats, plots ·
`tests/` correctness + leakage + env-replay tests · `experiments/` run
manifests and result CSVs · `reports/` data/feature/baseline/final reports.

## Honest scope of this build (see DECISIONS.md)
- Universe: 10 DJIA large caps (config lists the full 30); splits
  2010–18 / 2019–20 / 2021–24; costs always on (5 bps base, E4 sensitivity).
- Fundamentals are real point-in-time EDGAR data. **News/sentiment have no
  historical corpus in this environment**, so those features are neutral +
  `has_news` mask (SPEC's own missing-data rule); the FinBERT pipeline is
  implemented and unit-tested, ready for an FNSPID/API corpus.
- Training is pilot-scale (30k steps × 3 seeds) for CPU reproduction; configs
  carry the SPEC search spaces for a full GPU run.
- Headline results live in `reports/final_report.md` — generated from the
  actual experiment CSVs, including negative results if that is what ran.
