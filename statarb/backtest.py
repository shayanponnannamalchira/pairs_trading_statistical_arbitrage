"""Out-of-sample backtest with costs, metrics and charts."""
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from statarb.config import Config
from statarb.pairs import Pair
from statarb.strategy import generate_positions, hedged_spread, rolling_zscore


@dataclass
class PairResult:
    pair: Pair
    daily: pd.DataFrame
    trades: list  # net pnl per round trip, as a fraction of the pair's gross capital


def net_returns(pos: pd.Series, price_y: pd.Series, price_x: pd.Series, beta: float | pd.Series, cost_bps: float,
                borrow_bps: float = 0.0) -> pd.DataFrame:
    """Daily gross return, turnover, borrow fee and net return, per $1 of gross notional at entry.

    pos[t] = position held after the close of day t, so it earns day t+1's return. beta[t] belongs to the
    position held into day t. A trade buys a fixed number of shares: $1 of Y against $beta of X at the fill,
    then no trading until the exit. Leg values drift with prices, so the exit cost is charged on what the legs
    are worth at the exit. borrow_bps is a yearly fee on the short leg: X when long the spread, Y when short it.
    """
    p, y, x = pos.to_numpy(dtype=float), price_y.to_numpy(dtype=float), price_x.to_numpy(dtype=float)
    b = np.abs(np.broadcast_to(np.asarray(beta, dtype=float), p.shape))
    held = np.r_[0.0, p[:-1]]
    # Row of the fill behind the position held into each day (positions never flip without going flat first).
    opened = np.where((p != 0) & (held == 0), np.arange(len(p)), 0)
    fill = np.r_[0, np.maximum.accumulate(opened)[:-1]]
    w_y, w_x = 1.0 / (1.0 + b), b / (1.0 + b)
    value_y, value_x = w_y * y / y[fill], w_x * x / x[fill]          # leg values at today's close
    before_y, before_x = w_y * np.r_[y[0], y[:-1]] / y[fill], w_x * np.r_[x[0], x[:-1]] / x[fill]
    gross = held * ((value_y - before_y) - (value_x - before_x))
    opening, closing = (p != 0) & (held == 0), (p == 0) & (held != 0)
    turnover = opening * 1.0 + closing * (value_y + value_x)
    borrow = ((held > 0) * before_x + (held < 0) * before_y) * borrow_bps / 1e4 / 252
    return pd.DataFrame({"gross": gross, "turnover": turnover, "borrow": borrow,
                         "net": gross - turnover * cost_bps / 1e4 - borrow}, index=pos.index)


def extract_trades(pos: pd.Series, net: pd.Series) -> list:
    """Net pnl per round trip (entry cost + holding pnl + exit cost). No flips by construction."""
    trades, cur, prev = [], None, 0.0
    for p, n in zip(pos.to_numpy(), net.to_numpy(), strict=True):
        if p != prev:
            if cur is not None:
                trades.append(cur + n)
                cur = None
            if p != 0:
                cur = n
        elif cur is not None:
            cur += n
        prev = p
    return trades


def backtest_pair(prices: pd.DataFrame, pair: Pair, cfg: Config,
                  entry_ok: pd.Series | None = None) -> PairResult:
    spread, beta = hedged_spread(prices, pair, cfg)
    z = rolling_zscore(spread, cfg.z_window)               # trailing; warm-up uses train tail
    test = prices.index[prices.index >= pd.Timestamp(cfg.test_start)]
    if entry_ok is None:
        entry_ok = pd.Series(True, index=test)
    entry_ok = entry_ok.reindex(test).fillna(False).astype(bool) & (beta.loc[test] > 0)
    sig = generate_positions(z.loc[test], cfg, entry_ok)   # starts flat on first test day
    target = sig["target"]
    pos = target.shift(cfg.exec_lag).fillna(0.0).astype(float)
    pos.iloc[-1] = 0.0                                     # liquidate at end of test window
    # The hedge ratio is locked in when the signal fires and kept until that trade closes.
    locked = beta.loc[test].where(target != target.shift(1)).ffill()
    held_beta = locked.shift(cfg.exec_lag + 1).fillna(pair.beta)
    ledger = net_returns(pos, prices.loc[test, pair.y], prices.loc[test, pair.x], held_beta, cfg.cost_bps,
                         cfg.borrow_bps)
    daily = pd.concat([pd.DataFrame({"z": z.loc[test], "spread": spread.loc[test], "target": target, "pos": pos}),
                       ledger], axis=1)
    return PairResult(pair, daily, extract_trades(pos, daily["net"]))


def _bootstrap_rows(n: int, reps: int, block: int, seed: int) -> np.ndarray:
    """reps x n row numbers, made of randomly placed blocks of consecutive days (wrapping at the end)."""
    starts = np.random.default_rng(seed).integers(0, n, size=(reps, -(-n // block)))
    return (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n] % n


def _sharpes(sample: np.ndarray) -> np.ndarray:
    sd = sample.std(axis=1, ddof=1)
    return np.where(sd > 0, sample.mean(axis=1) / np.where(sd > 0, sd, 1.0), np.nan) * np.sqrt(252)


def sharpe_ci(net: pd.Series, reps: int = 2000, block: int = 10, seed: int = 0) -> tuple[float, float]:
    """95% interval for the annualized Sharpe ratio from a circular block bootstrap.

    Resampling blocks of consecutive days keeps volatility clustering and autocorrelation,
    which an i.i.d. formula ignores. Same method as the regime-detection project.
    """
    x = net.dropna().to_numpy()
    if len(x) < 2 * block:
        return np.nan, np.nan
    lo, hi = np.nanpercentile(_sharpes(x[_bootstrap_rows(len(x), reps, block, seed)]), [2.5, 97.5])
    return float(lo), float(hi)


def sharpe_gain(net: pd.Series, base: pd.Series, reps: int = 2000, block: int = 10, seed: int = 0) -> dict:
    """How much `net` improves on the Sharpe ratio of `base`, with a 95% interval.

    Both are resampled on the same days, because two versions of one strategy move together.
    """
    both = pd.concat([net, base], axis=1).dropna().to_numpy()
    rows = _bootstrap_rows(len(both), reps, block, seed)
    gain = _sharpes(both[rows, 0]) - _sharpes(both[rows, 1])
    lo, hi = np.nanpercentile(gain, [2.5, 97.5])
    point = _sharpes(both.T)
    return {"gain": float(point[0] - point[1]), "lo": float(lo), "hi": float(hi)}


def max_drawdown(equity: pd.Series) -> float:
    """Worst fall from a peak. The starting capital of 1 counts as a peak, so an early loss is not hidden."""
    return float((equity / np.maximum(equity.cummax(), 1.0) - 1).min())


def perf_stats(net: pd.Series, turnover: pd.Series, trades: list) -> dict:
    equity = (1 + net).cumprod()
    sd = net.std()
    return {
        "total_return": equity.iloc[-1] - 1,
        "sharpe": net.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
        "max_drawdown": max_drawdown(equity),
        "trades": len(trades),
        "win_rate": float(np.mean(np.array(trades) > 0)) if trades else np.nan,
        "turnover_per_year": turnover.sum() / (len(net) / 252),
    }


def portfolio_returns(results: list[PairResult]) -> pd.Series:
    """Equal-weight: each pair gets 1/N of capital."""
    return pd.concat([r.daily["net"] for r in results], axis=1).mean(axis=1)


def summarize(results: list[PairResult]) -> pd.DataFrame:
    rows = {f"{r.pair.y}/{r.pair.x}": perf_stats(r.daily["net"], r.daily["turnover"], r.trades)
            for r in results}
    turnover = pd.concat([r.daily["turnover"] for r in results], axis=1).mean(axis=1)
    all_trades = [t for r in results for t in r.trades]
    rows["PORTFOLIO"] = perf_stats(portfolio_returns(results), turnover, all_trades)
    return pd.DataFrame.from_dict(rows, orient="index")


def plot_equity(base: list[PairResult], ml: list[PairResult] | None, path: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    for r in base:
        ax.plot((1 + r.daily["net"]).cumprod(), lw=0.9, alpha=0.6, label=f"{r.pair.y}/{r.pair.x}")
    ax.plot((1 + portfolio_returns(base)).cumprod(), color="black", lw=2.5, label="Portfolio")
    if ml:
        ax.plot((1 + portfolio_returns(ml)).cumprod(), color="red", lw=2, ls="--",
                label="Portfolio + ML filter")
    ax.axhline(1.0, color="grey", lw=0.5)
    ax.set_title("Out-of-sample equity curves (net of costs)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pair(res: PairResult, cfg: Config, path: str) -> None:
    d = res.daily
    prev = d["pos"].shift(1).fillna(0.0)
    marks = {"long entry": ((d["pos"] == 1) & (prev == 0), "^", "green"),
             "short entry": ((d["pos"] == -1) & (prev == 0), "v", "red"),
             "exit": ((d["pos"] == 0) & (prev != 0), "x", "black")}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(d["spread"], lw=1)
    ax1.set_title(f"{res.pair.y}/{res.pair.x}: spread (beta={res.pair.beta:.2f}), test window")
    ax2.plot(d["z"], lw=1)
    for level, style in [(cfg.entry_z, "--"), (cfg.exit_z, ":"), (cfg.stop_z, "-.")]:
        for s in (1, -1):
            ax2.axhline(s * level, color="grey", ls=style, lw=0.8)
    for label, (mask, marker, color) in marks.items():
        ax1.scatter(d.index[mask], d["spread"][mask], marker=marker, c=color, s=50, label=label, zorder=3)
        ax2.scatter(d.index[mask], d["z"][mask], marker=marker, c=color, s=50, zorder=3)
    ax2.set_title("Rolling z-score")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
