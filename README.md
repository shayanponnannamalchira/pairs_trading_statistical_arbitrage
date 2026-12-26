# Pairs-Trading Statistical Arbitrage

[![tests](https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage/actions/workflows/tests.yml/badge.svg)](https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage/actions/workflows/tests.yml)

Does the classic cointegration pairs trade still make money in US stocks after costs? This project builds the full
strategy, tests it over 24 years and 10 sectors with pairs always chosen from past data, and checks whether the
statistics pick better pairs than chance.

**Answer: no.** From 2015 to 2026, over 1,086 trades in five sectors, the strategy earned a Sharpe ratio of 0.13 after costs. Randomly chosen pairs,
traded by the same rules, did at least as well 17% of the time. I then improved the strategy and tested it once on
unseen data, with the choice and pass mark committed beforehand. It failed: Sharpe ratio -0.16.

![Walk-forward results](docs/walk_forward.png)

**[Live dashboard](https://pairs-stat-arb.streamlit.app/)** | **[Project report (PDF)](docs/Project_Report.pdf)**

## Dashboard

Open the [live version](https://pairs-stat-arb.streamlit.app/), or run it yourself:

```bash
pip install -r requirements.txt
streamlit run app.py
```

It shows the finding by sector and year, the holdout test, how the method works, and a page where you can change the
rules and costs and see every trade.

![Dashboard](docs/dashboard.png)

## What is in it

- **Pair selection:** Engle-Granger in both directions, a Johansen trace test and a half-life filter.
- **Walk-forward engine:** choose pairs on 3 years, trade 6 months, roll forward. 24 periods, 20,926 pair tests, run in
  parallel.
- **Placebo test:** 1,000 random-pair portfolios per period, as a benchmark for the selection step.
- **Pre-registered holdout:** 32 versions compared on one dataset, then the chosen one run once on years and sectors
  never used before.
- **Two hedge ratios:** a fixed OLS fit, and a Kalman filter that updates daily.
- **ML entry filter:** logistic regression trained only on past data.
- **Realistic accounting:** next-day fills, a fixed number of shares per trade, costs on both legs, borrow fees, block-bootstrap intervals.
- **Look-ahead tests:** the test suite rewrites future prices and checks that no earlier trade changes.
- **Paper trading:** an optional Alpaca module that is a dry run by default.

## Results

### Walk-forward, 2015 to 2026

After 5 bps per side, per leg, and a 0.5% yearly borrow fee. The trading rules were set before the first
run and never tuned to it.

| Sector | Return / yr | Sharpe (95% CI) | Max drawdown | Sharpe, Kalman | Sharpe, ML filter | Placebo p |
|---|---|---|---|---|---|---|
| **All five** | 0.2% | 0.13 (-0.41 to 0.67) | -5.6% | 0.06 | 0.30 | 0.17 |
| Banks | 1.4% | 0.41 (-0.19 to 0.99) | -9.8% | 0.34 | 0.62 | 0.06 |
| Energy | -1.6% | -0.40 (-0.98 to 0.14) | -25.8% | -0.38 | -0.34 | 0.76 |
| Utilities | 0.1% | 0.04 (-0.53 to 0.65) | -8.8% | -0.12 | 0.13 | 0.65 |
| Staples | -0.4% | -0.20 (-0.74 to 0.35) | -7.2% | -0.07 | -0.13 | 0.76 |
| Semis | 1.3% | 0.29 (-0.25 to 0.81) | -8.0% | 0.23 | 0.33 | 0.09 |

Return, interval, drawdown and placebo columns are for the fixed hedge. Placebo p is the share of random-pair
portfolios that did at least as well.

- **Selection adds little.** The chosen pairs scored 0.13 against a random median of -0.07 (p = 0.17).
- **Banks look best, but not convincingly.** Their p-value of 0.058 becomes 0.29 once corrected for testing five sectors.
  The bank ML result (Sharpe 0.62) is the only one of 18 whose interval excludes zero, which is about what luck would give.
- **The ML filter is promising, not proven.** It raised the Sharpe ratio in all five sectors. Compared on the same days,
  the combined gain is 0.17, with an interval of -0.11 to 0.47. It hurt most other versions of the strategy (see the holdout test).
- **The Kalman hedge did not help.** Combined change: -0.07 (-0.37 to 0.22).
- **Costs matter.** The Sharpe ratio is 0.35 with no trading cost, 0.13 at 5 bps and -0.09 at 10 bps.
- **Close to market-neutral.** Beta to SPY is 0.018. Yearly alpha is 0.0% (t = -0.1).

### Holdout test: do improvements survive on unseen data?

Five changes were tried in all 32 combinations on the data above. A change was kept only if it helped on average over
the 16 matched comparisons. Three were kept: up to 20 pairs, no stop-loss, and more money in calmer pairs. The choice
and the pass mark were [committed](https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage/commit/511865ee3776feae4f512fa086af1ca04c3eb0f2)
before the unseen data was traded.

| Data | Original Sharpe (95% CI) | Improved Sharpe (95% CI) | Placebo p, improved |
|---|---|---|---|
| Seen: five sectors, 2015-2026 | 0.13 (-0.41 to 0.67) | 0.28 (-0.36 to 0.86) | |
| Unseen: same sectors, 2003-2014 | -0.20 (-0.69 to 0.33) | 0.00 (-0.51 to 0.56) | 0.77 |
| Unseen: five new sectors, 2015-2026 | -0.34 (-0.90 to 0.20) | -0.39 (-0.95 to 0.12) | 0.77 |
| **All unseen data** | -0.25 (-0.59 to 0.11) | **-0.16 (-0.52 to 0.19)** | **0.84** |

**Failed.** The pass mark was an interval above zero and a placebo p below 0.05. The improved version beat the original
by 0.09, but that is within luck (-0.11 to 0.29). It was not adjusted and re-run, because that would turn the holdout
into more training data.

### Single split, trained 2019-2022, tested 2023-2026

This is what `main.py` runs. Prices run to 2026-12-24.

| Universe | Strategy | Return | Sharpe (95% CI) | Max drawdown | Trades | Win rate |
|---|---|---|---|---|---|---|
| US banks | Baseline | 0.1% | 0.03 (-0.81 to 0.95) | -13.0% | 91 | 63% |
| US banks | With ML filter | 6.2% | 0.35 (-0.48 to 1.10) | -5.3% | 57 | 67% |
| US energy | Baseline | 4.4% | 0.27 (-0.68 to 1.16) | -7.6% | 76 | 62% |
| US energy | With ML filter | -5.9% | -0.40 (-1.30 to 0.49) | -12.2% | 51 | 53% |

Four of the five bank pairs contain Northern Trust (NTRS), so that portfolio is mostly one bet on one stock.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage
cd pairs_trading_statistical_arbitrage
pip install -r requirements.txt
python main.py                     # US banks, single split; writes a report, CSVs and charts to outputs/
python main.py --universe energy   # or banks, utilities, staples, semis
python main.py --live              # also print dry-run Alpaca orders (needs alpaca-py to see an account)
python -m statarb.walkforward      # the 12-year study; writes results/ (about 3 minutes on 9 cores)
python -m statarb.holdout develop  # compare 32 versions on the same data (about 2 minutes)
python -m statarb.holdout test     # the chosen version on unseen data (about 6 minutes)
```

Prices come from Yahoo Finance and are cached in `data/`. Yahoo revises adjusted prices and the test runs to today, so
a new run will differ slightly.

## Method

| Stage | What happens |
|---|---|
| Select (past data only) | Johansen trace test (95%) and Engle-Granger in both directions on log prices. Keep the pair only if all pass, hedge ratio > 0, half-life of 2-60 days. Rank by p-value and half-life, take the top 5. |
| Hedge | Fixed: OLS on the formation window. Kalman: alpha and beta follow random walks, with a memory of about 250 days so the filter does not absorb the gap being traded. Either way the ratio is locked while a trade is open. |
| Signal | Trailing 60-day z-score of the spread. Buy the spread at z < -2, sell at z > 2. |
| Exit | When z comes back within 0.5 of zero or crosses it. Stop at 4, or after 40 days. |
| Execution | Filled one day after the signal. Each trade holds a fixed number of shares until it closes. |
| ML filter | Logistic regression, fitted on past data, that skips entries unlikely to revert within 20 days. |
| Placebo | Random same-sector pairs with a positive hedge ratio, same number of pairs, same rules and costs. |

BUY means long $1 of Y and short $beta of X. SELL is the reverse. HOLD means no position.

![NTRS against the price PNC implies; dark gaps are open trades](docs/example_pair.png)

## Faults found and fixed

Running on real data, and later audits, exposed errors that the first unit tests missed. Each now has a regression test.

- **Stock-list order.** Pairs were tested in one direction only, so reversing the stock list cut the bank return from
  5.1% to 1.1%. Testing both directions and adding Johansen removed the dependence, and the return fell to 0.4%
  (0.1% with borrow fees). Most of the early "profit" was an accident of ordering.
- **Missed exits.** The exit rule was `|z| < 0.5`. On some days z jumped straight over that band (PNC/NTRS went from
  -2.18 to +1.40 overnight), so trades stayed open after they had already reverted.
- **Mixed return types.** Log returns were being compounded as if they were simple returns.
- **Free rebalancing.** Returns assumed both legs were reset to their starting ratio every day at no cost. Trades now
  hold a fixed number of shares, which lowered the 12-year Sharpe ratio from 0.16 to 0.13.
- **Hidden early losses.** Drawdown in the single split ignored a loss that began on day one.
- **Unsafe paper orders.** A repeat run could send orders twice, an expensive stock could leave one leg unhedged, and
  prices up to five days old could drive a signal. All three are now blocked.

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
| `main.py` | Command line |
| `app.py` | Streamlit dashboard |
| `statarb/pairs.py` | Cointegration tests and pair selection |
| `statarb/strategy.py` | Hedge ratios, z-score, trading rules |
| `statarb/backtest.py` | Returns, costs, metrics, charts |
| `statarb/walkforward.py` | Walk-forward study and placebo test |
| `statarb/holdout.py` | 32-version comparison and the one-time holdout test |
| `statarb/ml_filter.py` | Entry filter |
| `statarb/pipeline.py` | Single-split run: select, backtest, compare |
| `statarb/data.py`, `statarb/live.py`, `statarb/config.py` | Prices, Alpaca paper orders, every setting |
| `results/` | Saved output of the walk-forward and holdout studies |
| `docs/build_report.py` | Rebuilds the PDF report and the charts above |

## Limitations

- **Survivorship bias:** the stock lists are companies that still trade today, which flatters the results. CMA, CTRA and
  QRVO were left out because Yahoo no longer serves their history.
- Slippage, market impact and interest on idle cash are not modelled. Costs and borrow fees are flat assumptions.
- The holdout data has now been used once, so any new idea needs new data.
- Daily closing prices only, so gaps that open and close within a day are invisible.
- The Alpaca module has been tested only as a dry run without an account.

For research and education. Not investment advice.
