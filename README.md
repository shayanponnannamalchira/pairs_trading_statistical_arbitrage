# Pairs-Trading Statistical Arbitrage

[![tests](https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage/actions/workflows/tests.yml/badge.svg)](https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pairs-stat-arb.streamlit.app/)

Does the classic cointegration pairs trade still make money in US stocks after costs? This project builds the full
strategy, tests it over 12 years and 5 sectors on data it has not seen, and checks whether the statistics pick better
pairs than chance.

**Answer: no.** Over 1,086 trades the strategy earned a Sharpe ratio of 0.16 after costs. Randomly chosen pairs,
traded by the same rules, did at least as well 19% of the time.

![Walk-forward results](docs/walk_forward.png)

**[Live dashboard](https://pairs-stat-arb.streamlit.app/)** (takes about a minute to wake up) ·
**[Project report (PDF)](docs/Project_Report.pdf)**

## What is in it

- **Pair selection:** Engle-Granger in both directions, a Johansen trace test and a half-life filter.
- **Walk-forward engine:** choose pairs on 3 years, trade 6 months, roll forward. 24 periods, 20,926 pair tests, run in
  parallel.
- **Placebo test:** 1,000 random-pair portfolios per period, as a benchmark for the selection step.
- **Two hedge ratios:** a fixed OLS fit, and a Kalman filter that updates daily.
- **ML entry filter:** logistic regression trained only on past data.
- **Realistic accounting:** next-day fills, trading costs on both legs, borrow fees, block-bootstrap intervals.
- **Look-ahead tests:** the test suite rewrites future prices and checks that no earlier trade changes.
- **Dashboard and paper trading:** Streamlit app, plus an optional Alpaca module that is a dry run by default.

## Results

### Walk-forward, 2015 to 2026

After 5 bps per side, per leg, and a 0.5% yearly borrow fee. The settings were fixed before the run and not tuned afterwards.

| Sector | Return / yr | Sharpe (95% CI) | Max drawdown | Sharpe, Kalman | Sharpe, ML filter | Placebo p |
|---|---|---|---|---|---|---|
| **All five** | 0.3% | 0.16 (-0.40 to 0.71) | -5.1% | 0.09 | 0.34 | 0.19 |
| Banks | 1.6% | 0.45 (-0.15 to 1.04) | -9.6% | 0.34 | 0.66 | 0.05 |
| Energy | -1.7% | -0.40 (-0.97 to 0.15) | -26.1% | -0.34 | -0.33 | 0.81 |
| Utilities | 0.0% | 0.02 (-0.56 to 0.63) | -9.0% | -0.14 | 0.11 | 0.68 |
| Staples | -0.4% | -0.18 (-0.71 to 0.37) | -6.7% | -0.05 | -0.10 | 0.73 |
| Semis | 1.5% | 0.31 (-0.22 to 0.82) | -8.2% | 0.25 | 0.36 | 0.09 |

Return, interval, drawdown and placebo columns are for the fixed hedge. Placebo p is the share of random-pair
portfolios that did at least as well.

- **Selection adds little.** The chosen pairs scored 0.16 against a random median of -0.03 (p = 0.19).
- **Banks look best, but not convincingly.** Their p-value of 0.047 becomes 0.23 once corrected for testing five sectors.
  The bank ML result (Sharpe 0.66) is the only one of 18 whose interval excludes zero, which is about what luck would give.
- **The Kalman hedge did not help overall.** The ML filter raised the Sharpe ratio in all five sectors, but the combined
  interval still includes zero (-0.22 to 0.88).
- **Costs matter.** The Sharpe ratio is 0.37 with no trading cost, 0.16 at 5 bps and -0.05 at 10 bps.
- **Close to market-neutral.** Beta to SPY is 0.023. Yearly alpha is -0.1% (t = -0.1).

### Single split, trained 2019-2022, tested 2023-2026

This is what the dashboard's first tab shows. Prices run to 2026-12-24.

| Universe | Strategy | Return | Sharpe (95% CI) | Max drawdown | Trades | Win rate |
|---|---|---|---|---|---|---|
| US banks | Baseline | 0.1% | 0.03 (-0.82 to 0.95) | -13.0% | 91 | 64% |
| US banks | With ML filter | 6.4% | 0.37 (-0.47 to 1.13) | -4.8% | 57 | 67% |
| US energy | Baseline | 5.2% | 0.32 (-0.59 to 1.20) | -5.9% | 76 | 63% |
| US energy | With ML filter | -4.8% | -0.33 (-1.21 to 0.51) | -10.5% | 51 | 53% |

Four of the five bank pairs contain Northern Trust (NTRS), so that portfolio is mostly one bet on one stock.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage
cd pairs_trading_statistical_arbitrage
pip install -r requirements.txt
streamlit run app.py               # dashboard at http://localhost:8501
```

From the command line:

```bash
python main.py --universe energy   # single split; writes a report, CSVs and charts to outputs/
python main.py --live              # also print dry-run Alpaca orders (needs alpaca-py to see an account)
python -m statarb.walkforward      # the 12-year study; writes results/ (about 3 minutes on 7 cores)
```

Prices come from Yahoo Finance and are cached in `data/`. Yahoo revises adjusted prices and the test runs to today, so
a new run will differ slightly.

[![Dashboard](docs/dashboard.png)](https://pairs-stat-arb.streamlit.app/)

## Method

| Stage | What happens |
|---|---|
| Select (past data only) | Johansen trace test (95%) and Engle-Granger in both directions on log prices. Keep the pair only if all pass, hedge ratio > 0, half-life of 2-60 days. Rank by p-value and half-life, take the top 5. |
| Hedge | Fixed: OLS on the formation window. Kalman: alpha and beta follow random walks, with a memory of about 250 days so the filter does not absorb the gap being traded. Either way the ratio is locked while a trade is open. |
| Signal | Trailing 60-day z-score of the spread. Buy the spread at z < -2, sell at z > 2. |
| Exit | When z comes back within 0.5 of zero or crosses it. Stop at 4, or after 40 days. |
| Execution | Filled one day after the signal. |
| ML filter | Logistic regression, fitted on past data, that skips entries unlikely to revert within 20 days. |
| Placebo | Random same-sector pairs with a positive hedge ratio, same number of pairs, same rules and costs. |

BUY means long $1 of Y and short $beta of X. SELL is the reverse. HOLD means no position.

![Pair explorer](docs/pair-explorer.png)

## Bugs that changed the results

Running on real data exposed errors that the first unit tests missed. Each now has a regression test.

- **Stock-list order.** Pairs were tested in one direction only, so reversing the stock list cut the bank return from
  5.1% to 1.1%. Testing both directions and adding Johansen removed the dependence, and the return fell to 0.4%
  (0.1% with borrow fees). Most of the early "profit" was an accident of ordering.
- **Missed exits.** The exit rule was `|z| < 0.5`. On some days z jumped straight over that band (PNC/NTRS went from
  -2.18 to +1.40 overnight), so trades stayed open after they had already reverted.
- **Mixed return types.** Log returns were being compounded as if they were simple returns.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -n auto
ruff check .
```

The tests run offline on synthetic prices. GitHub Actions runs them on Python 3.10, 3.12 and 3.13.

## Project layout

| File | Purpose |
|---|---|
| `app.py`, `main.py` | Dashboard and command line |
| `statarb/pairs.py` | Cointegration tests and pair selection |
| `statarb/strategy.py` | Hedge ratios, z-score, trading rules |
| `statarb/backtest.py` | Returns, costs, metrics, charts |
| `statarb/walkforward.py` | Walk-forward study and placebo test |
| `statarb/ml_filter.py` | Entry filter |
| `statarb/pipeline.py` | Single-split run shared by the dashboard and command line |
| `statarb/data.py`, `statarb/live.py`, `statarb/config.py` | Prices, Alpaca paper orders, every setting |
| `results/` | Saved output of the walk-forward study |
| `docs/build_report.py` | Rebuilds the PDF report and the chart above |

## Limitations

- **Survivorship bias:** the stock lists are companies that still trade today, which flatters the results. CMA, CTRA and
  QRVO were left out because Yahoo no longer serves their history.
- Slippage, market impact and interest on idle cash are not modelled. Costs and borrow fees are flat assumptions.
- Daily closing prices only, so gaps that open and close within a day are invisible.
- The Alpaca module has been tested only as a dry run without an account.

For research and education. Not investment advice.
