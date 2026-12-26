"""Interactive dashboard: streamlit run app.py"""
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from statarb.backtest import PairResult, portfolio_returns, sharpe_ci
from statarb.config import UNIVERSES as TICKERS
from statarb.config import Config
from statarb.data import load_prices
from statarb.pairs import select_pairs
from statarb.pipeline import run_pipeline, split

BLUE, ORANGE, INK, MUTED, GRID, PAIR_GREY = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#c4c4c4"
UNIVERSES = {f"US {name}": tickers for name, tickers in TICKERS.items()}
RESULTS = Path(__file__).parent / "results"      # written by python -m statarb.walkforward
VARIANTS = {"static": "Fixed hedge", "kalman": "Kalman hedge", "ml": "Fixed hedge + ML filter"}
PCT = st.column_config.NumberColumn

st.set_page_config(page_title="Pairs Trading Lab", page_icon=":material/monitoring:", layout="wide")


@st.cache_data(ttl="6h", show_spinner="Loading prices...")
def cached_prices(universe: tuple) -> pd.DataFrame:
    return load_prices(Config(universe=list(universe)))


@st.cache_data(show_spinner="Testing every pair for cointegration (about 10 seconds)...")
def cached_selection(train: pd.DataFrame, pvalue_max: float, top_n: int):
    return select_pairs(train, Config(pvalue_max=pvalue_max, top_n=top_n))


def style(fig: go.Figure, height: int, y_title: str, y_format: str = "") -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      plot_bgcolor="white", paper_bgcolor="white", font=dict(color=INK),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=y_title, tickformat=y_format, tickfont_color=MUTED)
    return fig


def equity_chart(base: list[PairResult], ml: list[PairResult] | None, show_pairs: bool) -> go.Figure:
    fig = go.Figure()

    def add(net: pd.Series, name: str, color: str, width: float) -> None:
        fig.add_scatter(x=net.index, y=(1 + net).cumprod() - 1, name=name, mode="lines",
                        line=dict(color=color, width=width), hovertemplate="%{y:.1%}")

    if show_pairs:
        for r in base:
            add(r.daily["net"], f"{r.pair.y}/{r.pair.x}", PAIR_GREY, 1)
    add(portfolio_returns(base), "Portfolio", BLUE, 2)
    if ml:
        add(portfolio_returns(ml), "Portfolio + ML filter", ORANGE, 2)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    return style(fig, 420, "Cumulative return", ".0%")


def zscore_chart(res: PairResult, cfg: Config) -> go.Figure:
    d, prev = res.daily, res.daily["pos"].shift(1).fillna(0.0)
    fig = go.Figure()
    for level, name in [(cfg.entry_z, "entry"), (cfg.exit_z, "exit"), (cfg.stop_z, "stop")]:
        for sign in (1, -1):
            fig.add_hline(y=sign * level, line=dict(color=MUTED, width=1, dash="dash"), opacity=0.6,
                          annotation_text=f"{name} {sign * level:+g}", annotation_position="right",
                          annotation_font=dict(color=MUTED, size=11))
    fig.add_scatter(x=d.index, y=d["z"], name="z-score", mode="lines",
                    line=dict(color=BLUE, width=1.5), hovertemplate="%{y:.2f}")
    marks = [("Buy spread", (d["pos"] == 1) & (prev != 1), "triangle-up", "#00b894"),
             ("Sell spread", (d["pos"] == -1) & (prev != -1), "triangle-down", ORANGE),
             ("Close", (d["pos"] == 0) & (prev != 0), "circle", INK)]
    for name, mask, symbol, color in marks:
        fig.add_scatter(x=d.index[mask], y=d["z"][mask], name=name, mode="markers", hovertemplate="%{y:.2f}",
                        marker=dict(symbol=symbol, color=color, size=10, line=dict(color="white", width=1.5)))
    return style(fig, 420, "Spread z-score").update_layout(margin_r=80)


def results_table(table: pd.DataFrame) -> None:
    shown = table.rename_axis("pair").reset_index()
    for col in ("total_return", "max_drawdown", "win_rate"):
        shown[col] *= 100
    st.dataframe(shown, hide_index=True, width="stretch", column_config={
        "pair": "Pair",
        "total_return": PCT("Return", format="%.1f%%"),
        "sharpe": PCT("Sharpe", format="%.2f"),
        "max_drawdown": PCT("Max drawdown", format="%.1f%%"),
        "trades": PCT("Trades", format="%d"),
        "win_rate": PCT("Win rate", format="%.0f%%"),
        "turnover_per_year": PCT("Turnover / yr", format="%.1fx")})


@st.cache_data
def walk_forward_results() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    return (json.loads((RESULTS / "summary.json").read_text(encoding="utf-8")),
            pd.read_csv(RESULTS / "daily_returns.csv", index_col="date", parse_dates=True),
            pd.read_csv(RESULTS / "placebo_sharpes.csv"))


def placebo_chart(sharpes: pd.Series, actual: float) -> go.Figure:
    fig = go.Figure(go.Histogram(x=sharpes, nbinsx=40, marker_color=PAIR_GREY, name="Random pairs",
                                 hovertemplate="Sharpe %{x}: %{y} portfolios<extra></extra>"))
    fig.add_vline(x=actual, line=dict(color=BLUE, width=3), annotation_text=f"Selected pairs {actual:.2f}",
                  annotation_font_color=BLUE)
    return style(fig, 340, "Random portfolios").update_layout(hovermode="closest", bargap=0.05,
                                                              xaxis_title="Sharpe ratio", showlegend=False)


def walk_forward_tab() -> None:
    summary, daily, placebo = walk_forward_results()
    meta, rows = summary["meta"], pd.DataFrame(summary["rows"])
    st.markdown(f"Choose pairs on 3 years of prices, trade them for 6 months, roll forward and repeat: "
                f"**{meta['periods']} periods, {meta['start'][:4]} to {meta['end'][:4]}, {meta['trades']:,} trades**. "
                f"Fixed settings, so the sidebar does not change this tab.")
    sector = st.selectbox("Sector", ["all", *TICKERS], format_func=lambda s: "All five sectors" if s == "all" else s)
    mine = rows[rows["sector"] == sector].set_index("variant")
    test = summary["placebo"][sector]
    best = mine.loc["static"]
    tiles = st.columns(4)
    tiles[0].metric("Return per year", f"{best['annual_return']:.1%}")
    tiles[1].metric("Sharpe ratio", f"{best['sharpe']:.2f}")
    tiles[2].metric("Max drawdown", f"{best['max_drawdown']:.1%}")
    tiles[3].metric("Placebo p-value", f"{test['p_value']:.2f}",
                    help="Share of random-pair portfolios that did at least as well as the selected pairs.")
    fig = go.Figure()
    for variant, color in zip(VARIANTS, (BLUE, INK, ORANGE), strict=True):
        net = daily[f"{sector}_{variant}"].dropna()
        fig.add_scatter(x=net.index, y=(1 + net).cumprod() - 1, name=VARIANTS[variant], mode="lines",
                        line=dict(color=color, width=2), hovertemplate="%{y:.1%}")
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    st.plotly_chart(style(fig, 400, "Cumulative return", ".0%"), width="stretch")
    st.subheader("Do the chosen pairs beat random pairs?")
    st.plotly_chart(placebo_chart(placebo[sector], best["sharpe"]), width="stretch")
    st.caption(f"{len(placebo):,} portfolios of random same-sector pairs, traded with the same rules and costs.")
    st.subheader("All results")
    shown = rows.assign(variant=rows["variant"].map(VARIANTS))
    shown[["annual_return", "annual_vol", "max_drawdown"]] *= 100
    st.dataframe(shown, hide_index=True, width="stretch", column_config={
        "sector": "Sector", "variant": "Strategy",
        "annual_return": PCT("Return / yr", format="%.1f%%"), "annual_vol": PCT("Volatility", format="%.1f%%"),
        "sharpe": PCT("Sharpe", format="%.2f"), "sharpe_lo": PCT("95% low", format="%.2f"),
        "sharpe_hi": PCT("95% high", format="%.2f"), "max_drawdown": PCT("Max drawdown", format="%.1f%%"),
        "turnover_per_year": PCT("Turnover / yr", format="%.1fx")})


defaults = Config()
with st.sidebar:
    st.header("Settings")
    universe_name = st.selectbox("Stock universe", list(UNIVERSES))
    test_start = st.date_input("Test period starts", date.fromisoformat(defaults.test_start),
                               min_value=date(2021, 1, 1), max_value=date.today() - timedelta(days=180),
                               help="Pairs and hedge ratios are fitted only on data before this date.")
    top_n = st.slider("Pairs to trade", 1, 10, defaults.top_n)
    use_ml = st.toggle("Compare with ML entry filter", True)
    cost_bps = st.slider("Trading cost (bps per side, per leg)", 0.0, 30.0, defaults.cost_bps, 1.0)
    with st.expander("Trading rules"):
        entry_z = st.slider("Enter when |z| is above", 1.0, 3.0, defaults.entry_z, 0.25)
        exit_z = st.slider("Exit when z is back within", 0.0, 0.9, defaults.exit_z, 0.1)
        stop_z = st.slider("Stop out when |z| is above", 3.25, 6.0, defaults.stop_z, 0.25)
        z_window = st.slider("Z-score window (days)", 20, 120, defaults.z_window, 5)
        max_hold = st.slider("Longest holding period (days)", 10, 90, defaults.max_hold_days, 5)
    st.caption("Tuning these until the test result looks good is overfitting. The defaults are the reported result.")

    refresh = st.button("Refresh prices", icon=":material/refresh:")

cfg = Config(universe=list(UNIVERSES[universe_name]), test_start=str(test_start),
             train_end=str(test_start - timedelta(days=1)), top_n=top_n, cost_bps=cost_bps, entry_z=entry_z,
             exit_z=exit_z, stop_z=stop_z, z_window=z_window, max_hold_days=max_hold)

st.title("Pairs Trading Lab")
st.caption("Finds cointegrated stock pairs on past data, then tests a mean-reversion strategy on data it has not seen.")

try:
    if refresh:
        with st.spinner("Downloading prices..."):
            load_prices(cfg, refresh=True)
        cached_prices.clear()
    prices = cached_prices(tuple(cfg.universe))
    train, _ = split(prices, cfg)
    result = run_pipeline(prices, cfg, use_ml, cached_selection(train, cfg.pvalue_max, cfg.top_n))
except (RuntimeError, ValueError) as err:
    st.error(str(err))
    st.stop()

if not result.pairs:
    st.warning("No pair passed the cointegration and half-life filters for this training period. "
               "Try a different test start date or universe.")
    st.stop()

missing = sorted(set(cfg.universe) - set(prices.columns))
if missing:
    st.warning(f"Left out for lack of price data: {', '.join(missing)}. Use Refresh prices in the sidebar to retry.")

overview, history, explorer, signals_tab, method = st.tabs(
    ["Performance", "12-year walk-forward", "Pair explorer", "Latest signals", "Method and limits"])

with history:
    walk_forward_tab()

with overview:
    total, (lo, hi) = result.base_tbl.loc["PORTFOLIO"], sharpe_ci(portfolio_returns(result.base))
    tiles = st.columns(5)
    tiles[0].metric("Return after costs", f"{total['total_return']:.1%}")
    tiles[1].metric("Sharpe ratio", f"{total['sharpe']:.2f}")
    tiles[2].metric("Max drawdown", f"{total['max_drawdown']:.1%}")
    tiles[3].metric("Trades", f"{total['trades']:.0f}")
    tiles[4].metric("Win rate", "n/a" if pd.isna(total["win_rate"]) else f"{total['win_rate']:.0%}")
    if pd.notna(lo):
        st.info(f"95% interval for the Sharpe ratio: {lo:.2f} to {hi:.2f}. "
                + ("It includes zero, so this result could be luck." if lo <= 0 <= hi else "It excludes zero."))

    ticker, count = Counter(t for p in result.pairs for t in (p.y, p.x)).most_common(1)[0]
    if count > 1 and count > len(result.pairs) / 2:
        st.warning(f"{ticker} is in {count} of the {len(result.pairs)} pairs, so the portfolio is much less "
                   "diversified than it looks.")

    st.subheader("Equity curve, test period only")
    show_pairs = st.checkbox("Show individual pairs")
    st.plotly_chart(equity_chart(result.base, result.ml, show_pairs), width="stretch")

    st.subheader("Results by pair")
    results_table(result.base_tbl)
    st.download_button("Download CSV", result.base_tbl.to_csv(), "results_baseline.csv", "text/csv")
    if result.ml_tbl is not None:
        st.subheader("With the ML entry filter")
        results_table(result.ml_tbl)
    elif use_ml:
        st.caption("The ML filter had too few training examples, so it was not used.")

with explorer:
    labels = [f"{p.y}/{p.x}" for p in result.pairs]
    chosen = result.base[labels.index(st.selectbox("Pair", labels))]
    p = chosen.pair
    facts = st.columns(3)
    facts[0].metric("Hedge ratio", f"{p.beta:.2f}", help=f"For each $1 of {p.y}, trade ${p.beta:.2f} of {p.x}.")
    facts[1].metric("Half-life", f"{p.half_life:.0f} days", help="Typical time for half a gap to close, in training.")
    facts[2].metric("Cointegration p-value", f"{p.pvalue:.4f}")
    st.plotly_chart(zscore_chart(chosen, cfg), width="stretch")
    st.caption(f"Buy spread = long {p.y}, short {p.x}. Sell spread = the reverse. "
               "Markers sit on the fill day, one day after the signal.")

with signals_tab:
    st.subheader(f"As of the {result.signals['as_of'].iloc[0]:%d %b %Y} close")
    st.dataframe(result.signals[["pair", "z", "signal", "meaning"]], hide_index=True, width="stretch",
                 column_config={"pair": "Pair", "z": PCT("Z-score", format="%.2f"), "signal": "Signal",
                                "meaning": "What it means"})
    st.caption("BUY and SELL show the position the rules would hold now, including trades already open. "
               "Research output, not investment advice. The dashboard never places orders.")

with method:
    info = result.info
    st.markdown(f"""
**How it works**

1. **Train** ({result.train.index[0]:%b %Y} to {result.train.index[-1]:%b %Y}): test every pair for cointegration,
   fit the hedge ratio, and keep the best {cfg.top_n}.
2. **Test** ({result.test.index[0]:%b %Y} to {result.test.index[-1]:%b %Y}): trade those pairs with everything frozen.
   Signals fill one day later. Every trade pays {cfg.cost_bps:g} bps per side, per leg, and short legs pay a
   {cfg.borrow_bps / 100:g}% yearly borrow fee.

**What to keep in mind**

- {info['n_tests']} pairs were tested and {info['n_coint']} passed Engle-Granger in both
  directions (p < {cfg.pvalue_max}) and the Johansen test.
  At most about {info['expected_false_positives_upper_bound']} would pass by chance alone.
- This is one train/test split, so one draw of luck. The walk-forward tab repeats the test over 12 years.
- The universe is made of companies that still exist today (survivorship bias).
- Slippage and market impact are not modelled.
""")
