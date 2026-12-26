"""Unit tests for the strategy logic. Offline: no network needed."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from statarb import data
from statarb.backtest import extract_trades, max_drawdown, net_returns, sharpe_gain
from statarb.config import Config
from statarb.live import orders_to_place, print_orders, target_shares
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
    flat = pd.Series(100.0, index=pos.index)
    d = net_returns(pos, flat, flat, beta=1.0, cost_bps=5)
    assert np.isclose(d["net"].sum(), -2 * 5 / 1e4) and np.isclose(d["turnover"].sum(), 2)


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
    pos = pd.Series([0.0, 0, 1, 0], index=idx)
    assert np.isclose(net_returns(pos, prices["Y"], prices["X"], 1.0, 0)["gross"].iloc[-1], 0.05)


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


def test_trade_is_a_fixed_number_of_shares():
    """Total PnL is shares x price change. Compounding daily $1-vs-$beta returns assumes free rebalancing."""
    y, x = pd.Series([50, 100, 120, 90, 150.0]), pd.Series([20, 40, 50, 60, 44.0])
    pos = pd.Series([0, 1, 1, 1, 0.0])
    d = net_returns(pos, y, x, beta=0.5, cost_bps=10)
    legs = (y / 100 / 1.5, 0.5 * x / 40 / 1.5)
    assert np.isclose(d["gross"].sum(), (legs[0].iloc[-1] - legs[0].iloc[1]) - (legs[1].iloc[-1] - legs[1].iloc[1]))
    assert np.isclose(d["turnover"].iloc[-1], legs[0].iloc[-1] + legs[1].iloc[-1])   # exit cost on exit value


def test_drawdown_counts_a_loss_from_the_start():
    assert np.isclose(max_drawdown(pd.Series([0.9, 0.95, 0.93])), -0.10)


def test_sharpe_gain_is_paired():
    base = pd.Series(np.random.default_rng(0).normal(0, 0.01, 1500))
    same, better = sharpe_gain(base, base), sharpe_gain(base + 0.0005, base)
    assert same == {"gain": 0.0, "lo": 0.0, "hi": 0.0} and better["lo"] > 0


def test_stale_cache_is_refreshed(tmp_path, monkeypatch):
    """Signals must not be computed from last week's close just because a cache file exists."""
    now = pd.Timestamp.today().normalize()
    old = pd.DataFrame({"A": 1.0, "B": 2.0}, index=pd.bdate_range("2019-01-01", now - pd.Timedelta(days=4)))
    monkeypatch.setattr(data, "_download", lambda cfg: calls.append(1) or old)
    calls, cfg = [], Config(universe=["A", "B"], data_dir=str(tmp_path))
    data.load_raw(cfg)
    data.load_raw(cfg)
    assert len(calls) == 1          # just downloaded: do not ask again
    path = data.cache_path(cfg)
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime - 13 * 3600))
    data.load_raw(cfg)
    assert len(calls) == 2


def test_live_never_opens_one_leg_alone():
    prices = pd.DataFrame({"Y": [10.0], "X": [5000.0]})
    signals = pd.DataFrame({"pair": ["Y/X"], "signal": ["BUY"]})
    pairs = [Pair("Y", "X", 1.0, 0.0, 0.01, 10.0)]
    assert target_shares(signals, pairs, prices, Config(live_capital_usd=2000)) == {"Y": 0, "X": 0}
    assert target_shares(signals, pairs, prices, Config(live_capital_usd=20000)) == {"Y": 1000, "X": -2}


def test_live_closes_before_reversing():
    assert orders_to_place({"JPM": -5}, {"JPM": 3}, ["JPM"]) == {"JPM": -3}


@pytest.mark.parametrize("open_orders, sent", [([], {"Y": 100.0, "X": 100.0}), (["Y"], {})])
def test_live_does_not_resend_while_orders_are_open(monkeypatch, open_orders, sent):
    submitted = {}

    class Client:
        def __init__(self, *args, paper):
            assert paper            # never a real-money account

        def get_all_positions(self):
            return []

        def get_orders(self):
            return [SimpleNamespace(symbol=s) for s in open_orders]

        def submit_order(self, order):
            submitted[order.symbol] = order.qty

    for name, attrs in {"alpaca": {}, "alpaca.trading": {}, "alpaca.trading.client": {"TradingClient": Client},
                        "alpaca.trading.enums": {"OrderSide": SimpleNamespace(BUY="buy", SELL="sell"),
                                                 "TimeInForce": SimpleNamespace(DAY="day")},
                        "alpaca.trading.requests": {"MarketOrderRequest": SimpleNamespace}}.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    monkeypatch.setenv("ALPACA_API_KEY", "test")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test")
    signals = pd.DataFrame({"pair": ["Y/X"], "signal": ["BUY"]})
    print_orders(pd.DataFrame({"Y": [10.0], "X": [10.0]}), signals, [Pair("Y", "X", 1.0, 0.0, 0.01, 10.0)],
                 Config(universe=["Y", "X"], live_capital_usd=2000), execute=True)
    assert submitted == sent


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
