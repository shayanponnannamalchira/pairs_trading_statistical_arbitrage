# Pairs-Trading Statistical Arbitrage

Finds cointegrated stock pairs within a sector, backtests a z-score mean-reversion strategy on data it has not
seen, and shows the current BUY / SELL / HOLD signal for each pair. Includes an interactive dashboard, an optional
machine-learning entry filter, and an optional Alpaca paper-trading module.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pairs-stat-arb.streamlit.app/)

**Live dashboard: [pairs-stat-arb.streamlit.app](https://pairs-stat-arb.streamlit.app/)** (the first load after a quiet spell takes about a minute while the app wakes up and downloads prices)

[![Dashboard](docs/dashboard.png)](https://pairs-stat-arb.streamlit.app/)

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage
cd pairs_trading_statistical_arbitrage
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501. The first run downloads prices from Yahoo Finance and caches them
in `data/`.

To use the command line instead:

```bash
python main.py                     # US banks; writes a report, CSVs and charts to outputs/
python main.py --universe energy   # US energy
python main.py --live              # also print dry-run Alpaca orders (needs alpaca-py to see an account)
```

## Results

Trained on 2019-2022, tested on 3 Jan 2023 to 18 Dec 2026 (995 trading days). Figures are after costs of 5 bps per
side, per leg. All selected pairs are included, profitable or not. Sharpe intervals use a block bootstrap.

| Universe | Strategy | Return | Sharpe (95% CI) | Max drawdown | Trades | Win rate |
|---|---|---|---|---|---|---|
| US banks | Baseline | 0.4% | 0.05 (-0.81 to 0.93) | -12.8% | 91 | 64% |
| US banks | With ML filter | 6.7% | 0.38 (-0.40 to 1.08) | -4.8% | 57 | 67% |
| US energy | Baseline | 5.6% | 0.35 (-0.54 to 1.22) | -5.8% | 76 | 63% |
| US energy | With ML filter | -4.5% | -0.31 (-1.21 to 0.57) | -10.4% | 51 | 53% |

**There is no statistically reliable edge here.**

- Every Sharpe interval includes zero.
- The ML filter helped on banks and hurt on energy, so it does not generalize.
- For banks, 8 of 210 pairs passed the stricter selection, when up to about 10 could pass by chance.
- Four of the five bank pairs contain Northern Trust (NTRS), so the bank portfolio is mostly one bet on one stock.
- An earlier version tested each pair in one direction only (Y on X), so the result depended on the order of the
  stock list: reversing it cut the bank baseline from 5.1% to 1.1%. Selection now tests both directions and a
  Johansen test, so the order no longer matters (a regression test checks this). With the stricter selection the
  bank baseline fell from 5.1% to 0.4%, so the earlier figure was largely a product of the stock-list order.

Yahoo revises adjusted prices, and the test window runs to today, so a new run will differ slightly.

## Method

| Stage | What happens |
|---|---|
| Select (training data only) | Engle-Granger test on log prices for every pair, in both directions, plus a Johansen trace test (95%). Keep the pair only if all three pass, hedge ratio > 0, half-life of 2-60 days. Rank by p-value and half-life, take the top 5. |
| Signal | Trailing 60-day z-score of the spread. Buy the spread at z < -2, sell at z > 2. |
| Exit | When z comes back within 0.5 of zero or crosses it. Stop at 4, or after 40 days. |
| Execution | Filled one day after the signal. Hedge ratios stay frozen throughout the test. |
| ML filter | Logistic regression, fitted on training data, that skips entries unlikely to revert within 20 days. |

BUY means long $1 of Y and short $beta of X. SELL is the reverse. HOLD means no position.

![Pair explorer](docs/pair-explorer.png)

## Two bugs that changed the results

Running on real data exposed errors that the original unit tests missed. Both now have regression tests.

- **Missed exits.** The exit rule was `|z| < 0.5`. On some days z jumped straight over that band (PNC/NTRS went from
  -2.18 to +1.40 overnight), so trades stayed open after they had already reverted.
- **Mixed return types.** Log returns were being compounded as if they were simple returns.

Fixing them lowered the bank baseline from 6.3% (Sharpe 0.35) to 5.1% (Sharpe 0.28).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests run offline and cover the trading rules, cost and PnL accounting, data caching, order generation, the
dashboard, and look-ahead bias: rewriting future prices must not change the chosen pairs or any earlier position.

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `main.py` | Command-line entry point and report |
| `pipeline.py` | Select, backtest and compare; shared by the two above |
| `pairs.py`, `strategy.py`, `ml_filter.py` | Pair selection, trading rules, entry filter |
| `backtest.py` | Returns, costs, metrics, charts |
| `data.py` | Download, cache and clean prices |
| `live.py` | Alpaca paper orders; dry run unless `--execute` is given |
| `config.py` | Every setting in one place |
| [`docs/Project_Report.pdf`](docs/Project_Report.pdf) | Project report: method, results, what changed and limits (5 pages) |
| [`docs/build_report.py`](docs/build_report.py) | Rebuilds the report from the code and cached prices (`pip install reportlab`) |

## Limitations

- One train/test split is a single draw, not proof of an edge.
- Survivorship bias: the universe is companies that still trade today. CMA and CTRA had to be removed because Yahoo no
  longer serves their history.
- Borrow fees, slippage, market impact and the cost of daily rebalancing are not modelled.
- The Sharpe interval comes from a circular block bootstrap (10-day blocks), which allows for autocorrelation but still assumes the test period is representative.
- The Alpaca module has been tested only as a dry run without an account.

For research and education. Not investment advice.
