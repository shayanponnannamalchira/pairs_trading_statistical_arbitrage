"""End-to-end tests on synthetic prices: plumbing and look-ahead checks, not evidence of any edge."""
import numpy as np
import pandas as pd
import pytest

import main
from statarb.config import Config
from statarb.pipeline import run_pipeline

CFG = Config(universe=["A", "B", "C", "D"])


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    """A/B and C/D share a random-walk trend plus a mean-reverting gap, so they are cointegrated."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2019-01-01", "2024-12-31")
    out = {}
    for y, x in [("A", "B"), ("C", "D")]:
        trend = 4 + rng.normal(0, 0.012, len(idx)).cumsum()
        gap = np.zeros(len(idx))
        for t in range(1, len(idx)):
            gap[t] = 0.92 * gap[t - 1] + rng.normal(0, 0.01)
        out[x], out[y] = np.exp(trend), np.exp(trend + gap)
    return pd.DataFrame(out, index=idx)


def test_pipeline_finds_the_planted_pairs(prices):
    r = run_pipeline(prices, CFG)
    assert {frozenset((p.y, p.x)) for p in r.pairs} >= {frozenset("AB"), frozenset("CD")}
    assert r.base_tbl.loc["PORTFOLIO", "trades"] > 0 and r.ml_tbl is not None
    assert len(r.signals) == len(r.pairs)


def test_no_lookahead(prices):
    """Rewriting the future must not change the pairs, the ML filter, or any earlier position."""
    cut = pd.Timestamp("2024-01-02")
    changed = prices.copy()
    noise = np.random.default_rng(1).normal(0, 0.05, changed.loc[cut:].shape).cumsum(axis=0)
    changed.loc[cut:] = changed.loc[cut:] * np.exp(noise)
    a, b = run_pipeline(prices, CFG), run_pipeline(changed, CFG)
    assert a.pairs == b.pairs and a.ml_filter.threshold == b.ml_filter.threshold
    for before, after in zip(a.base + a.ml, b.base + b.ml, strict=True):
        pd.testing.assert_frame_equal(before.daily[: cut - pd.Timedelta(days=1)],
                                      after.daily[: cut - pd.Timedelta(days=1)])


def test_higher_costs_never_help(prices):
    cheap = run_pipeline(prices, CFG, use_ml=False).base_tbl
    dear = run_pipeline(prices, Config(universe=CFG.universe, cost_bps=50), use_ml=False).base_tbl
    assert (dear["total_return"] < cheap["total_return"]).all()


def test_overlapping_windows_are_rejected(prices):
    with pytest.raises(ValueError, match="overlap"):
        run_pipeline(prices, Config(universe=CFG.universe, test_start="2022-01-01"))


def test_command_line_writes_a_report(prices, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "load_prices", lambda cfg, refresh=False: prices)
    monkeypatch.setattr("sys.argv", ["main.py", "--live"])
    main.main()
    report = (tmp_path / "outputs" / "REPORT.md").read_text(encoding="utf-8")
    assert "Baseline" in report and "DRY RUN" in capsys.readouterr().out
    assert (tmp_path / "outputs" / "equity_curves.png").exists()


def test_execute_needs_live(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--execute"])
    with pytest.raises(SystemExit):
        main.main()
