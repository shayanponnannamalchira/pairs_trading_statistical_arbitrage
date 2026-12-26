"""Development and holdout protocol, on synthetic prices."""
import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from statarb import holdout
from statarb.config import HOLDOUT_UNIVERSES, UNIVERSES, Config
from statarb.holdout import CHANGES, ORIGINAL, Version, choose, pair_weights, run_set
from statarb.pairs import Pair, select_closest
from statarb.walkforward import run_study

CFG = Config(formation_days=300, trading_days=100, top_n=2)
EVERYTHING = Version(True, True, True, True, True)


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    rng, n, out = np.random.default_rng(5), 500, {}
    for a, b in ("AB", "CD"):
        x, gap = 4 + rng.normal(0, 0.012, n).cumsum(), np.zeros(n)
        for t in range(1, n):
            gap[t] = 0.9 * gap[t - 1] + rng.normal(0, 0.01)
        out[b], out[a] = np.exp(x), np.exp(x + gap)
    return pd.DataFrame(out, index=pd.bdate_range("2015-01-01", periods=n))


def test_original_version_is_the_published_study(raw):
    mine = run_set({"s": raw}, CFG, [ORIGINAL], draws=0, jobs=1)["ledgers"]["s", ORIGINAL]["net"]
    published = run_study({"s": raw}, CFG, draws=2)["daily"]["s_static"]
    np.testing.assert_allclose(mine, published, atol=1e-12)


@pytest.mark.parametrize("version", [EVERYTHING, Version(many=True, no_stop=True, inverse_vol=True)])
def test_no_lookahead_in_strategy_or_placebo(raw, version):
    changed = raw.copy()
    changed.iloc[430:] *= np.exp(np.random.default_rng(1).normal(0, 0.05, changed.iloc[430:].shape).cumsum(axis=0))
    a, b = (run_set({"s": px}, CFG, [ORIGINAL, version], draws=4, jobs=1) for px in (raw, changed))
    pd.testing.assert_frame_equal(a["ledgers"]["s", version].iloc[:129], b["ledgers"]["s", version].iloc[:129])
    pd.testing.assert_frame_equal(a["random"]["s"].iloc[:129], b["random"]["s"].iloc[:129])
    assert a["ledgers"]["s", version]["net"].abs().sum() > 0


def test_calmer_pairs_get_more_money():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=400)
    px = pd.DataFrame({k: np.exp(rng.normal(0, s, 400).cumsum()) for k, s in
                       [("a", 0.005), ("b", 0.005), ("c", 0.008), ("d", 0.008), ("e", 0.05), ("f", 0.05)]}, index=idx)
    pairs = [Pair(y, x, 1.0, 0.0, 0.01, 10.0) for y, x in ("ab", "cd", "ef")]
    w = pair_weights(px, pairs, True)
    assert w[0] > w[1] > w[2] and np.isclose(w.mean(), 1) and (pair_weights(px, pairs, False) == 1).all()
    assert w.max() / w.min() <= 4 + 1e-9


def test_distance_method_finds_the_closest_prices(raw):
    assert {(p.y, p.x) for p in select_closest(raw, 2)} == {("A", "B"), ("C", "D")}


def test_choice_follows_the_average_effect_not_the_luckiest_version():
    rows = [dict(zip(CHANGES, f, strict=True)) for f in product([False, True], repeat=len(CHANGES))]
    table = pd.DataFrame(rows)
    table["sharpe"] = 0.2 * table["many"] - 0.1 * table["ml"] - 0.01 * (table["distance"] + table["no_stop"]
                                                                        + table["inverse_vol"])
    table.loc[len(table) - 1, "sharpe"] = 0.5      # one lucky version with everything switched on
    chosen, effect = choose(table)
    assert chosen.many and not chosen.ml and effect["many"] > 0


def test_holdout_sectors_share_no_stock_with_development():
    used = {t for u in UNIVERSES.values() for t in u}
    held = [t for u in HOLDOUT_UNIVERSES.values() for t in u]
    assert not used & set(held) and len(held) == len(set(held))


def test_both_steps_run_and_the_holdout_never_overlaps_development(raw, tmp_path, monkeypatch, capsys):
    early = raw.copy()
    early.index = pd.bdate_range(end=raw.index[300], periods=len(raw))     # runs up to the first development day
    monkeypatch.setattr(holdout, "load", lambda universes, cfg: {
        s: early if cfg.start == "2000-01-01" else raw for s in list(universes)[:1]})
    holdout.develop(CFG, 1, tmp_path)
    holdout.test(CFG, 1, tmp_path, draws=3)
    got = json.loads((tmp_path / "holdout.json").read_text())
    assert len(pd.read_csv(tmp_path / "versions.csv")) == 32 and isinstance(got["passed"], bool)
    assert got["span"]["earlier years"][1] < str(raw.index[300].date()) == got["span"]["new sectors"][0]
