# Agentic Portfolio Optimizer

**An interactive, research-oriented portfolio optimization platform that compares classic allocation strategies with deep reinforcement learning agents across US and Indian markets.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-6F42C1)

> **Disclaimer:** This project is for research and educational purposes only. Backtests do not guarantee future performance and do not constitute investment advice.

---

## What This Project Does

Agentic Portfolio Optimizer combines portfolio simulation, saved experiment results, and trained reinforcement learning policies in a single Streamlit application.

The application lets users:

- Compare **PPO, A2C, and SAC** allocation agents with established baselines.
- Explore the **US and Indian (NSE) equity markets**.
- Run a strategy under configurable starting capital and trading costs.
- Build a custom monthly or buy-and-hold portfolio mix.
- Compare two strategies using the same backtest window and fee assumptions.
- Inspect equity curves, drawdowns, Sharpe ratios, turnover, returns, and transaction costs.
- Download simulation results as CSV, text, or PDF reports.

## Dashboard Preview

The dashboard includes the portfolio simulator, side-by-side comparison, research results, and a plain-language help section.

<p align="center">
  <img src="reports/figures/e1_test_equity.png" alt="Test equity curve comparison" width="90%">
</p>

## Strategies

| Strategy | Type | Description |
|---|---|---|
| Buy and Hold | Classic baseline | Allocates once and holds the initial weights |
| Equal Weight | Classic baseline | Rebalances to equal weights on a selected schedule |
| Smart Optimizer (MVO) | Classic quantitative | Mean-variance optimization with a cost-aware backtest |
| PPO | Reinforcement learning | Proximal Policy Optimization agent |
| A2C | Reinforcement learning | Advantage Actor-Critic agent |
| SAC | Reinforcement learning | Soft Actor-Critic agent |
| Custom Mix | User-defined | Adjustable weights with monthly rebalancing or buy-and-hold behavior |

## Markets

| Market | Universe | Test period | Currency |
|---|---|---:|---|
| United States | 10 large-cap DJIA constituents | 2021-01-01 to 2024-12-31 | USD |
| India | 10 large-cap NSE/NIFTY constituents | 2021-01-01 to 2024-12-31 | INR |

US and Indian data are included in the repository as processed daily return and feature stores. Trained seed-0 policy checkpoints are also included for both markets.

### India Data Scope

The India integration uses real NSE price-based data and price-derived technical features. Company fundamentals are not currently included for Indian stocks.

## Results and Metrics

The backtest reports:

- Final portfolio value
- Cumulative and annualized return
- Annualized volatility
- Sharpe ratio
- Maximum drawdown
- Turnover
- Transaction costs
- Benchmark-relative information when applicable

Saved experiment outputs are stored in [`experiments/results/`](experiments/results/), and equity and allocation figures are stored in [`reports/figures/`](reports/figures/).

## Quick Start

### macOS or Linux

```bash
git clone https://github.com/HarshPawar-7/Agentic-Portfolio-Optimizer.git
cd Agentic-Portfolio-Optimizer
chmod +x run.sh
./run.sh
```

The script creates `.venv` if necessary, installs `requirements.txt`, and launches Streamlit.

### Windows

```bat
git clone https://github.com/HarshPawar-7/Agentic-Portfolio-Optimizer.git
cd Agentic-Portfolio-Optimizer
run.bat
```

### Manual Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit, normally <http://localhost:8501>.

## Project Structure

```text
.
|-- app.py                       # Streamlit dashboard
|-- configs/                     # Market, environment, feature, and agent settings
|-- data/
|   |-- processed/               # US processed returns and features
|   `-- processed_in/            # Indian processed returns and features
|-- experiments/
|   |-- results/                 # CSV and JSON experiment summaries
|   `-- runs/                    # Saved PPO, A2C, and SAC checkpoints
|-- reports/
|   `-- figures/                 # Generated research and portfolio charts
|-- src/
|   |-- agents/                  # Training, tuning, and policy evaluation
|   |-- baselines/               # Buy-and-hold, equal weight, and MVO
|   |-- data/                    # Price, fundamentals, and news loaders
|   |-- envs/                    # Gymnasium portfolio environment and rewards
|   |-- evaluation/              # Backtesting, metrics, statistics, and plots
|   |-- features/                # Technical and sentiment feature pipelines
|   `-- utils/                   # Configuration, I/O, and reproducibility helpers
|-- requirements.txt
|-- run.sh
`-- run.bat
```

## How the Research Split Works

For both markets, the included data follows a time-based split:

1. **Training:** 2010-01-01 to 2018-12-31
2. **Validation:** 2019-01-01 to 2020-12-31
3. **Test:** 2021-01-01 to 2024-12-31

The reinforcement learning agents are evaluated on held-out test data. Changing the trading-fee slider stress-tests a saved policy under a new transaction-cost assumption; it does not retrain or refit the agent.

## Configuration

Market universes and data splits are defined in:

- [`configs/data.yaml`](configs/data.yaml) - US market configuration
- [`configs/india.yaml`](configs/india.yaml) - Indian market configuration
- [`configs/features.yaml`](configs/features.yaml) - feature engineering settings
- [`configs/env.yaml`](configs/env.yaml) - portfolio environment settings
- [`configs/ppo.yaml`](configs/ppo.yaml), [`configs/a2c.yaml`](configs/a2c.yaml), [`configs/sac.yaml`](configs/sac.yaml) - agent settings

## Documentation

- [`GUIDE.md`](GUIDE.md) - end-user dashboard guide
- [`PROJECT_README.md`](PROJECT_README.md) - research-system overview
- [`Portfolio Dashboard.html`](Portfolio%20Dashboard.html) - standalone dashboard export

## Data and Model Notes

- US fundamentals and feature coverage depend on the included snapshot and its preprocessing pipeline.
- Included RL checkpoints are pilot-scale, seed-0 artifacts.
- Backtested performance can vary across seed, period, fee, data, and rebalancing assumptions.
- The dashboard is designed to make limitations visible; saved results should not be interpreted as guaranteed live-trading performance.

## Contributing

Contributions are welcome. Good areas include:

- Additional markets and market-specific data sources
- New portfolio baselines
- New reinforcement learning or allocation agents
- Transaction-cost and slippage modeling
- Walk-forward validation and out-of-sample testing
- Dashboard accessibility and visualization improvements

Please keep experimental claims tied to saved, reproducible artifacts and preserve the train/validation/test separation.

## License

This repository is intended for research and educational use. Review third-party package licenses and any market data-provider terms before reuse or redistribution.
