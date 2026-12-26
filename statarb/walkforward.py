"""Walk-forward study: choose pairs on 3 years, trade them for 6 months, roll forward, repeat.

    python -m statarb.walkforward            # every sector; writes results/

Each trading period uses only data from before it, and the periods never overlap, so joining them gives one
long out-of-sample record instead of the single train/test split in main.py.

It also runs a placebo test. In every period it draws random same-sector pairs and trades them with identical
rules and costs. If cointegration testing adds anything, the selected pairs must beat the random ones.
"""
import argparse
import json
import os
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed

from statarb.backtest import PairResult, backtest_pair, max_drawdown, sharpe_ci, sharpe_gain
from statarb.config import UNIVERSES, Config
from statarb.data import load_raw
from statarb.ml_filter import fit_entry_filter
from statarb.pairs import Pair, fit_hedge, select_pairs

START = "2012-01-01"
VARIANTS = ["static", "ml", "kalman"]
LEDGER = ["gross", "turnover", "borrow", "net"]
COST_GRID = [0, 2, 5, 10, 20]


@dataclass
class Period:
    days: pd.DatetimeIndex
    ledgers: dict           # variant -> daily LEDGER columns for the sector portfolio
    placebo: np.ndarray     # days x draws, net return of random-pair portfolios
    pairs: list             # one record per selected pair
    n_tests: int
    ml_used: bool


def periods(n_days: int, cfg: Config) -> list[tuple[int, int, int]]:
    """(formation start, trading start, trading end) as row numbers; the end is exclusive."""
    return [(t - cfg.formation_days, t, min(t + cfg.trading_days, n_days))
            for t in range(cfg.formation_days, n_days - 1, cfg.trading_days)]


def period_prices(raw: pd.DataFrame, bounds: tuple[int, int, int]) -> pd.DataFrame:
    """Prices for one period. A stock qualifies on formation data alone, never on what happens later."""
    first, trade, end = bounds
    window = raw.iloc[first:end].ffill(limit=3)
    complete = window.columns[window.iloc[: trade - first].notna().all()]
    return window[complete].ffill()     # a stock that stops trading keeps its last price


def sector_ledger(results: list[PairResult], days: pd.DatetimeIndex, slots: int) -> pd.DataFrame:
    """Each pair gets 1/slots of capital. If fewer pairs qualify, the rest stays in cash."""
    total = pd.DataFrame(0.0, index=days, columns=LEDGER)
    for r in results:
        total += r.daily[LEDGER]
    return total / slots


def random_portfolios(prices: pd.DataFrame, formation: pd.DataFrame, k: int, draws: int, seed: int,
                      cfg: Config, days: pd.DatetimeIndex) -> np.ndarray:
    """Net returns of `draws` portfolios of k random pairs. The only screen is a positive hedge ratio."""
    if k == 0 or draws == 0:
        return np.zeros((len(days), draws))
    logp, nets = np.log(formation), []
    for y, x in combinations(prices.columns, 2):
        alpha, beta = fit_hedge(logp[y], logp[x])
        if beta > 0:
            nets.append(backtest_pair(prices, Pair(y, x, beta, alpha, np.nan, np.nan), cfg).daily["net"].to_numpy())
    pool, rng = np.column_stack(nets), np.random.default_rng(seed)
    picks = np.array([rng.choice(pool.shape[1], size=k, replace=False) for _ in range(draws)])
    return pool[:, picks].sum(axis=2) / cfg.top_n


def run_period(raw: pd.DataFrame, bounds: tuple[int, int, int], cfg: Config, draws: int, seed: int) -> Period:
    prices, n_form = period_prices(raw, bounds), bounds[1] - bounds[0]
    formation, days = prices.iloc[:n_form], prices.index[n_form:]
    cfg = replace(cfg, train_end=str(formation.index[-1].date()), test_start=str(days[0].date()))
    pairs, info = select_pairs(formation, cfg)
    static = [backtest_pair(prices, p, cfg) for p in pairs]
    kalman = [backtest_pair(prices, p, replace(cfg, hedge="kalman")) for p in pairs]
    filt = fit_entry_filter(formation, pairs, cfg) if pairs else None
    ml = [backtest_pair(prices, p, cfg, filt.entry_ok(prices, p, cfg)) for p in pairs] if filt else static
    records = [{"start": days[0].date(), "end": days[-1].date(), **asdict(p), "trades": len(r.trades),
                "wins": sum(t > 0 for t in r.trades), "net_return": (1 + r.daily["net"]).prod() - 1}
               for p, r in zip(pairs, static, strict=True)]
    return Period(days, {v: sector_ledger(r, days, cfg.top_n)
                         for v, r in zip(VARIANTS, (static, ml, kalman), strict=True)},
                  random_portfolios(prices, formation, len(pairs), draws, seed, cfg, days), records,
                  info["n_tests"], filt is not None)


def sharpe(net: np.ndarray | pd.Series):
    """Annualised Sharpe ratio down the first axis."""
    x = np.asarray(net)
    return x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(252)


def stats(ledger: pd.DataFrame) -> dict:
    net = ledger["net"]
    equity, (lo, hi) = (1 + net).cumprod(), sharpe_ci(net)
    return {"annual_return": equity.iloc[-1] ** (252 / len(net)) - 1, "annual_vol": net.std() * np.sqrt(252),
            "sharpe": float(sharpe(net)), "sharpe_lo": lo, "sharpe_hi": hi,
            "max_drawdown": max_drawdown(equity),
            "turnover_per_year": ledger["turnover"].mean() * 252}


def market_exposure(net: pd.Series, market: pd.Series) -> dict:
    """Regress on the market with Newey-West errors: is this return really market-neutral?"""
    both = pd.DataFrame({"net": net, "mkt": market}).dropna()
    fit = sm.OLS(both["net"], sm.add_constant(both["mkt"])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return {"beta": fit.params["mkt"], "beta_t": fit.tvalues["mkt"],
            "alpha_per_year": fit.params["const"] * 252, "alpha_t": fit.tvalues["const"]}


def placebo_test(actual: float, random_sharpes: np.ndarray) -> dict:
    """One-sided p-value: how often do random pairs do at least as well as the selected ones?"""
    return {"median": float(np.median(random_sharpes)), "p95": float(np.percentile(random_sharpes, 95)),
            "p_value": float((1 + (random_sharpes >= actual).sum()) / (1 + len(random_sharpes)))}


def run_study(raw: dict[str, pd.DataFrame], cfg: Config, market: pd.Series | None = None, draws: int = 1000,
              jobs: int = 1) -> dict:
    """`raw` maps sector name -> prices. Returns the summary plus the daily series behind it."""
    tasks = [(s, i, b) for s, px in raw.items() for i, b in enumerate(periods(len(px), cfg))]
    done = Parallel(n_jobs=jobs)(delayed(run_period)(raw[s], b, cfg, draws, seed=1000 * list(raw).index(s) + i)
                                 for s, i, b in tasks)
    by_sector = {s: [p for (name, *_), p in zip(tasks, done, strict=True) if name == s] for s in raw}
    ledgers = {(s, v): pd.concat([p.ledgers[v] for p in ps]) for s, ps in by_sector.items() for v in VARIANTS}
    placebo = {s: pd.DataFrame(np.vstack([p.placebo for p in ps]), index=ledgers[s, "static"].index)
               for s, ps in by_sector.items()}
    # "all" puts an equal share of capital in each sector.
    for v in VARIANTS:
        ledgers["all", v] = sum(ledgers[s, v] for s in raw).dropna() / len(raw)
    placebo["all"] = sum(placebo[s] for s in raw).dropna() / len(raw)

    pairs = pd.DataFrame([{"sector": s, **rec} for s, ps in by_sector.items() for p in ps for rec in p.pairs])
    random_sharpes = pd.DataFrame({s: sharpe(px) for s, px in placebo.items()}) if draws else None
    summary = {"rows": [{"sector": s, "variant": v, **stats(led)} for (s, v), led in ledgers.items()]}
    base = ledgers["all", "static"]
    if draws:
        summary["placebo"] = {s: placebo_test(float(sharpe(ledgers[s, "static"]["net"])), random_sharpes[s])
                              for s in placebo}
    summary["gain"] = {s: {v: sharpe_gain(ledgers[s, v]["net"], ledgers[s, "static"]["net"])
                           for v in VARIANTS[1:]} for s in placebo}
    if market is not None:
        summary["market"] = {v: market_exposure(ledgers["all", v]["net"], market) for v in VARIANTS}
    summary["costs"] = [{"cost_bps": c, "variant": v, "sharpe": float(sharpe(
        ledgers["all", v].eval(f"gross - turnover * {c} / 1e4 - borrow")))} for c in COST_GRID for v in VARIANTS]
    summary["meta"] = {
        "start": str(base.index[0].date()), "end": str(base.index[-1].date()), "days": len(base),
        "periods": max(len(ps) for ps in by_sector.values()), "placebo_draws": draws,
        "pair_tests": sum(p.n_tests for ps in by_sector.values() for p in ps), "pairs_traded": len(pairs),
        "trades": int(pairs["trades"].sum()), "win_rate": float(pairs["wins"].sum() / pairs["trades"].sum()),
        "periods_with_ml": sum(p.ml_used for ps in by_sector.values() for p in ps), "sector_periods": len(tasks),
        "formation_days": cfg.formation_days, "trading_days": cfg.trading_days, "cost_bps": cfg.cost_bps,
        "borrow_bps": cfg.borrow_bps}
    daily = pd.DataFrame({f"{s}_{v}": led["net"] for (s, v), led in ledgers.items()})
    return {"summary": summary, "daily": daily, "pairs": pairs, "placebo": random_sharpes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=1000, help="random portfolios in the placebo test")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    ap.add_argument("--end", help="last date to use, YYYY-MM-DD (default: today)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = Config(start=START, end=args.end)
    raw = {s: load_raw(replace(cfg, universe=list(t))).loc[START:args.end].dropna(how="all")
           for s, t in UNIVERSES.items()}
    spy = load_raw(replace(cfg, universe=["SPY", "IWM"]))["SPY"].pct_change()
    study = run_study(raw, cfg, spy, args.draws, args.jobs)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(study["summary"], indent=1), encoding="utf-8")
    study["daily"].round(6).to_csv(out / "daily_returns.csv", index_label="date", lineterminator="\n")
    study["pairs"].round(4).to_csv(out / "pairs.csv", index=False, lineterminator="\n")
    study["placebo"].round(4).to_csv(out / "placebo_sharpes.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(study["summary"]["rows"]).round(3).to_string(index=False))
    print(json.dumps({k: study["summary"][k] for k in ("meta", "placebo", "market")}, indent=1))


if __name__ == "__main__":
    main()
