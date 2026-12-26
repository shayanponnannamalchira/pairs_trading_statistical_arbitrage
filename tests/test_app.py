"""Runs the dashboard without a browser. Prices are synthetic; the study pages read the real results/ files."""
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from statarb import data


def fake_prices(cfg, refresh=False):
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2019-01-01", "2025-06-30")
    common, out = 4 + rng.normal(0, 0.012, len(idx)).cumsum(), {}
    for ticker in cfg.universe[:4]:
        gap = np.zeros(len(idx))
        for t in range(1, len(idx)):
            gap[t] = 0.92 * gap[t - 1] + rng.normal(0, 0.01)
        out[ticker] = np.exp(common + gap)
    return pd.DataFrame(out, index=idx)


def no_internet(cfg, refresh=False):
    raise RuntimeError("no usable price data")


def open_page(page: str) -> AppTest:
    st.cache_data.clear()
    app = AppTest.from_file("../app.py", default_timeout=120)
    app.session_state["page"] = page
    return app.run()


@pytest.mark.parametrize("page, words", [("The finding", "Random pairs did as well"), ("The final exam", "It failed"),
                                         ("How it works", "cointegration")])
def test_study_pages_need_no_prices(monkeypatch, page, words):
    monkeypatch.setattr(data, "load_prices", no_internet)
    app = open_page(page)
    assert not app.exception
    assert words in " ".join([m.label for m in app.metric] + [e.value for e in [*app.error, *app.markdown]])


def test_every_sector_can_be_shown():
    app = open_page("The finding")
    for sector in app.selectbox[0].options:
        app.selectbox[0].select(sector).run()
        assert not app.exception


def test_explorer_reacts_to_costs(monkeypatch):
    monkeypatch.setattr(data, "load_prices", fake_prices)
    app = open_page("Try it yourself")
    assert not app.exception and not app.error
    before = app.metric[0].value
    next(s for s in app.slider if s.label.startswith("Cost")).set_value(30.0).run()
    assert not app.exception and app.metric[0].value != before


def test_explorer_explains_a_failed_download(monkeypatch):
    monkeypatch.setattr(data, "load_prices", no_internet)
    app = open_page("Try it yourself")
    assert not app.exception and "could not be downloaded" in app.error[0].value
