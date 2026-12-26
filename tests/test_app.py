"""Runs the dashboard headlessly on synthetic prices."""
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from statarb import data


@pytest.fixture
def app(monkeypatch):
    def fake_prices(cfg, refresh=False):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2019-01-01", "2025-06-30")
        common = 4 + rng.normal(0, 0.012, len(idx)).cumsum()
        out = {}
        for ticker in cfg.universe[:4]:
            gap = np.zeros(len(idx))
            for t in range(1, len(idx)):
                gap[t] = 0.92 * gap[t - 1] + rng.normal(0, 0.01)
            out[ticker] = np.exp(common + gap)
        return pd.DataFrame(out, index=idx)

    st.cache_data.clear()
    monkeypatch.setattr(data, "load_prices", fake_prices)
    yield AppTest.from_file("../app.py", default_timeout=120)
    st.cache_data.clear()


def test_dashboard_renders_and_reacts_to_costs(app):
    app.run()
    assert not app.exception and not app.error
    assert any(m.label == "Placebo p-value" for m in app.metric)      # walk-forward tab rendered
    before = app.metric[0].value
    next(s for s in app.slider if s.label.startswith("Trading cost")).set_value(30.0).run()
    assert not app.exception and app.metric[0].value != before


def test_dashboard_explains_a_failed_download(app, monkeypatch):
    def fail(cfg, refresh=False):
        raise RuntimeError("no usable price data")

    monkeypatch.setattr(data, "load_prices", fail)
    app.run()
    assert not app.exception and "no usable price data" in app.error[0].value
