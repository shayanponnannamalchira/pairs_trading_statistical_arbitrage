"""Walk-forward engine, Kalman hedge and borrow fee, on synthetic prices."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from statarb.backtest import backtest_pair, net_returns
from statarb.config import Config
from statarb.pairs import Pair
from statarb.strategy import hedged_spread
from statarb.walkforward import period_prices, periods, placebo_test, run_study

CFG = Config(formation_days=300, trading_days=100, top_n=2, start="2015-01-01")


def cointegrated(n: int, seed: int, beta=1.0, half: float = 0.92) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x, gap = 4 + rng.normal(0, 0.012, n).cumsum(), np.zeros(n)
    for t in range(1, n):
        gap[t] = half * gap[t - 1] + rng.normal(0, 0.01)
    return np.exp(x), np.exp(beta * x + gap)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    idx = pd.bdate_range("2015-01-01", periods=560)
    (b, a), (d, c) = cointegrated(560, 7), cointegrated(560, 8)
    return pd.DataFrame({"A": a, "B": b, "C": c, "D": d}, index=idx)


def test_trading_periods_tile_the_sample_without_overlap():
    got = periods(560, CFG)
    assert got == [(0, 300, 400), (100, 400, 500), (200, 500, 560)]


def test_stock_eligibility_ignores_the_future(raw):
    px = raw.copy()
    px.iloc[350:, 0] = np.nan       # A stops trading during the trading period
    px.iloc[:50, 1] = np.nan        # B has no early history
    got = period_prices(px, (0, 300, 400))
    assert list(got.columns) == ["A", "C", "D"] and not got.isna().any().any()
    assert got["A"].iloc[-1] == px["A"].iloc[349]


def test_study_has_no_lookahead(raw):
    """Changing prices from day 450 on must leave every earlier return untouched, in every variant."""
    changed = raw.copy()
    noise = np.random.default_rng(1).normal(0, 0.05, changed.iloc[450:].shape).cumsum(axis=0)
    changed.iloc[450:] *= np.exp(noise)
    a, b = (run_study({"s": px}, CFG, draws=5)["daily"] for px in (raw, changed))
    pd.testing.assert_frame_equal(a.iloc[:149], b.iloc[:149])      # row 0 of `daily` is day 300
    assert not a.iloc[150:].equals(b.iloc[150:])


def test_study_reports_every_variant_and_combines_sectors(raw):
    study = run_study({"one": raw, "two": raw}, CFG, market=raw["A"].pct_change(), draws=5)
    assert len(study["summary"]["rows"]) == 9 and study["summary"]["meta"]["periods"] == 3
    daily = study["daily"]
    np.testing.assert_allclose(daily["all_static"], (daily["one_static"] + daily["two_static"]) / 2)
    cost = pd.DataFrame(study["summary"]["costs"]).query("variant == 'static'")["sharpe"]
    assert cost.is_monotonic_decreasing


def test_placebo_p_value():
    r = np.arange(99) / 100
    assert placebo_test(2.0, r)["p_value"] == 0.01 and placebo_test(-1.0, r)["p_value"] == 1.0


def test_borrow_fee_is_charged_on_the_short_leg_only():
    pos = pd.Series([1.0, 1, 0, -1, -1, 0])
    flat = pd.Series(10.0, index=pos.index)
    borrow = net_returns(pos, flat, flat, 3.0, 0, borrow_bps=252)["borrow"] * 1e4
    np.testing.assert_allclose(borrow, [0, 0.75, 0.75, 0, 0.25, 0.25])   # short X is 3/4 of gross, short Y 1/4


def drifting_pair():
    n, rng = 1200, np.random.default_rng(4)
    x = rng.normal(0, 0.02, n).cumsum()
    beta = np.where(np.arange(n) < 500, 1.0, np.minimum(1.0 + (np.arange(n) - 500) / 700, 1.6))
    y = np.cumsum(beta * np.diff(x, prepend=0)) + rng.normal(0, 0.01, n)
    prices = pd.DataFrame({"Y": np.exp(4 + y), "X": np.exp(4 + x)}, index=pd.bdate_range("2015-01-01", periods=n))
    train_end = str(prices.index[499].date())
    return prices, Pair("Y", "X", 1.0, 0.0, 0.01, 10.0), Config(hedge="kalman", train_end=train_end,
                                                                 test_start=str(prices.index[500].date()),
                                                                 kalman_memory_days=60)


def test_kalman_follows_a_drifting_hedge_ratio():
    prices, pair, cfg = drifting_pair()
    _, beta = hedged_spread(prices, pair, cfg)
    assert abs(beta.iloc[499] - 1.0) < 0.15 and beta.iloc[-1] > 1.3     # true value ends at 1.6


def test_kalman_is_causal():
    prices, pair, cfg = drifting_pair()
    full, part = hedged_spread(prices, pair, cfg), hedged_spread(prices.iloc[:800], pair, cfg)
    for a, b in zip(full, part, strict=True):
        pd.testing.assert_series_equal(a.iloc[:800], b)


def test_hedge_ratio_is_locked_for_the_life_of_a_trade():
    """Daily PnL must equal a hand-built position that uses the beta known when the signal fired."""
    prices, pair, cfg = drifting_pair()
    d = backtest_pair(prices, pair, cfg).daily
    beta = hedged_spread(prices, pair, cfg)[1]
    signal = np.flatnonzero((d["target"] != 0) & (d["target"].shift(1, fill_value=0) == 0))[0]
    b, day = beta.loc[d.index[signal]], d.index[signal + 2]     # signal at t, filled t+1, first return t+2
    ret = prices.pct_change().loc[day]
    assert np.isclose(d["gross"].loc[day], d["target"].iloc[signal] * (ret["Y"] - b * ret["X"]) / (1 + b))


def test_unknown_hedge_is_rejected():
    prices, pair, cfg = drifting_pair()
    with pytest.raises(ValueError, match="Unknown hedge"):
        hedged_spread(prices, pair, replace(cfg, hedge="magic"))
