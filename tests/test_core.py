"""Unit tests for the strategy logic. Offline: no network needed."""
import numpy as np
import pandas as pd

from statarb import data
from statarb.backtest import backtest_pair, extract_trades, net_returns
from statarb.config import Config
from statarb.live import orders_to_place
from statarb.ml_filter import label_events
from statarb.pairs import Pair, half_life
from statarb.strategy import generate_positions, rolling_zscore


def test_zscore_is_causal():
    s = pd.Series(np.random.default_rng(0).normal(size=300).cumsum())
    pd.testing.assert_series_equal(rolling_zscore(s, 60).iloc[:200], rolling_zscore(s.iloc[:200], 60))


def test_state_machine():
    z = pd.Series([0, -2.5, -1.0, 0.2, 0, 2.5, 4.5, 3.0, 2.5, 0.1, 2.5])
    out = generate_positions(z, Config())
    assert list(out["target"]) == [0, 1, 1, 0, 0, -1, 0, 0, 0, 0, -1]  # stop-out blocks re-entry


def test_costs_round_trip():
    pos = pd.Series([0, 1, 1, 0, 0.0])
    _, turnover, _, net = net_returns(pos, pd.Series(0.0, index=pos.index), beta=1.0, cost_bps=5)
    assert np.isclose(net.sum(), -2 * 5 / 1e4) and turnover.sum() == 2


def test_trade_pnl():
    pos = pd.Series([0, 1, 1, 0, 0.0])
    net = pd.Series([0, -0.0005, 0.01, 0.0015, 0.0])
    trades = extract_trades(pos, net)
    assert len(trades) == 1 and np.isclose(trades[0], 0.011)


def test_half_life():
    rng, s = np.random.default_rng(1), [0.0]
    for _ in range(5000):
        s.append(0.9 * s[-1] + rng.normal())
    assert 5 < half_life(pd.Series(s)) < 8.5   # true value is about 6.6


def test_exit_when_z_jumps_over_the_exit_band():
    """z can gap from one side of the band to the other without ever printing |z| < exit_z."""
    z = pd.Series([0, -2.2, 1.4, 0.8, 0, 2.2, -1.4, -0.8])
    out = generate_positions(z, Config())
    assert list(out["target"]) == [0, 1, 0, 0, 0, -1, 0, 0]


def test_stop_block_clears_when_z_jumps_over_the_exit_band():
    z = pd.Series([0, 2.5, 4.5, 3.0, -1.0, -2.5])
    assert list(generate_positions(z, Config())["target"]) == [0, -1, 0, 0, 0, 1]


def test_time_stop():
    out = generate_positions(pd.Series([-2.5] * 6), Config(max_hold_days=3))
    assert list(out["target"]) == [1, 1, 1, 0, 0, 0]
    assert out["event"].iloc[3] == "timeout"


def test_ml_label_counts_a_jump_over_the_band_as_reversion():
    z = pd.Series([-2.5, 1.0, 1.0, 5.0])
    assert label_events(z, Config(ml_horizon=3)).iloc[0] == 1


def test_backtest_uses_simple_returns():
    """Long Y +10%, X flat, beta 1, no costs: earn 5% on gross capital, not log(1.1)/2."""
    idx = pd.bdate_range("2023-01-02", periods=4)
    prices = pd.DataFrame({"Y": [100, 100, 100, 110.0], "X": [50.0] * 4}, index=idx)
    cfg = Config(test_start="2023-01-02", z_window=2, cost_bps=0)
    res = backtest_pair(prices, Pair("Y", "X", 1.0, 0.0, 0.01, 10.0), cfg)
    assert np.isclose(res.daily["spread_ret"].iloc[-1], 0.10)


def test_cache_is_reused_when_a_ticker_has_no_data(tmp_path, monkeypatch):
    idx = pd.bdate_range("2019-01-01", "2019-12-31")
    frame = pd.DataFrame({"A": 1.0, "B": 2.0}, index=idx)
    calls = []
    monkeypatch.setattr(data, "_download", lambda cfg: calls.append(1) or frame)
    cfg = Config(universe=["A", "B", "GONE"], end="2019-12-31", data_dir=str(tmp_path))
    first, second = data.load_prices(cfg), data.load_prices(cfg)
    assert len(calls) == 1 and list(second.columns) == ["A", "B"] and first.shape == second.shape


def test_tickers_dropped_from_a_batch_are_retried(monkeypatch):
    idx = pd.bdate_range("2019-01-01", periods=30)

    def flaky(tickers, cfg):
        available = {"A": 1.0, "B": np.nan if len(tickers) > 1 else 2.0, "GONE": np.nan}
        return pd.DataFrame({t: available[t] for t in tickers}, index=idx)

    monkeypatch.setattr(data, "_fetch_close", flaky)
    got = data._download(Config(universe=["A", "B", "GONE"]))
    assert (got["B"] == 2.0).all() and got["GONE"].isna().all()


def test_live_orders_leave_unrelated_holdings_alone():
    orders = orders_to_place({"JPM": 5, "BAC": -3}, {"JPM": 2, "AAPL": 10, "WFC": 4}, ["JPM", "BAC", "WFC"])
    assert orders == {"BAC": -3, "JPM": 3, "WFC": -4}


def test_sharpe_ci_brackets_point_estimate():
    import numpy as np
    import pandas as pd

    from statarb.backtest import sharpe_ci

    rng = np.random.default_rng(1)
    net = pd.Series(rng.normal(0.0005, 0.01, 1000))
    lo, hi = sharpe_ci(net)
    point = net.mean() / net.std() * np.sqrt(252)
    assert lo < point < hi
    assert sharpe_ci(net) == (lo, hi)   # deterministic for a fixed seed


def test_pair_selection_ignores_column_order():
    import numpy as np
    import pandas as pd

    from statarb.config import Config
    from statarb.pairs import select_pairs

    rng = np.random.default_rng(2)
    n = 750
    x = np.cumsum(rng.normal(0, 0.01, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.9 * spread[t - 1] + rng.normal(0, 0.005)
    noise = np.cumsum(rng.normal(0, 0.01, n))
    prices = pd.DataFrame({"AAA": np.exp(4 + x), "BBB": np.exp(4 + 0.8 * x + spread),
                           "CCC": np.exp(4 + noise)},
                          index=pd.bdate_range("2019-01-01", periods=n))
    cfg = Config()
    fwd, _ = select_pairs(prices, cfg)
    rev, _ = select_pairs(prices[prices.columns[::-1]], cfg)
    key = lambda ps: sorted((p.y, p.x, round(p.beta, 8)) for p in ps)  # noqa: E731
    assert fwd and key(fwd) == key(rev)


def test_johansen_separates_cointegrated_from_independent_walks():
    import numpy as np
    import pandas as pd

    from statarb.pairs import johansen_passes

    rng = np.random.default_rng(3)
    n = 750
    x = np.cumsum(rng.normal(0, 0.01, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.9 * spread[t - 1] + rng.normal(0, 0.005)
    linked = pd.DataFrame({"y": 0.8 * x + spread, "x": x})
    independent = pd.DataFrame({"y": np.cumsum(rng.normal(0, 0.01, n)), "x": x})
    assert johansen_passes(linked)
    assert johansen_passes(linked[["x", "y"]])   # symmetric in the two series
    assert not johansen_passes(independent)
