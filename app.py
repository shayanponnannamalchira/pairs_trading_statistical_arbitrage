"""Interactive dashboard: streamlit run app.py

The first three pages read the saved study in results/, so they open at once and need no internet. Only
"Try it yourself" downloads prices.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from statarb.backtest import PairResult, portfolio_returns, sharpe_ci
from statarb.config import UNIVERSES, Config
from statarb.data import load_prices
from statarb.pairs import select_pairs
from statarb.pipeline import run_pipeline, split

ROOT = Path(__file__).parent
REPO = "https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage"
# Same two inks as the report: petrol = the strategy and gains, ochre = the alternative and losses, grey = chance.
INK, PETROL, OCHRE, CHANCE, RULE = "#1C2430", "#005F73", "#C27700", "#8A949B", "#D5DBDE"
VARIANTS = {"static": ("Original", PETROL), "ml": ("With ML filter", OCHRE), "kalman": ("Kalman hedge", CHANCE)}
CHANGES = {"distance": "Choose pairs by price distance", "many": "Hold up to 20 pairs", "no_stop": "No stop-loss",
           "inverse_vol": "More money in calmer pairs", "ml": "Machine-learning filter"}
PAGES = ["The finding", "The final exam", "How it works", "Try it yourself"]

st.set_page_config(page_title="Pairs trading after costs", page_icon=":material/monitoring:", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def study() -> dict:
    folder = ROOT / "results"
    out = {name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
           for name in ("summary", "holdout", "chosen")}
    out["rows"] = pd.DataFrame(out["summary"]["rows"]).set_index(["sector", "variant"])
    out["exam"] = pd.DataFrame(out["holdout"]["rows"]).set_index(["set", "sector", "version"])
    out["daily"] = pd.read_csv(folder / "daily_returns.csv", index_col="date", parse_dates=True)
    out["random"] = pd.read_csv(folder / "placebo_sharpes.csv")
    out["versions"] = pd.read_csv(folder / "versions.csv")
    return out


@st.cache_data(ttl="6h", show_spinner="Downloading prices from Yahoo Finance...")
def cached_prices(sector: str) -> pd.DataFrame:
    return load_prices(Config(universe=list(UNIVERSES[sector])))


@st.cache_data(show_spinner="Testing every pair for cointegration...")
def cached_selection(sector: str, train: pd.DataFrame):
    return select_pairs(train, Config(universe=list(UNIVERSES[sector])))


# ------------------------------------------------------------------ helpers
def name(sector: str) -> str:
    return "All five sectors" if sector == "all" else sector.capitalize()


def pct(x: float, dp: int = 1) -> str:
    return f"{round(x * 100, dp) + 0.0:.{dp}f}%"      # + 0.0 turns -0.0 into 0.0


def style(fig: go.Figure, height: int, **layout) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=36, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK, size=14), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **layout)
    fig.update_xaxes(gridcolor=RULE, linecolor=RULE, zeroline=False)
    fig.update_yaxes(gridcolor=RULE, zeroline=False)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def growth(net: pd.Series) -> pd.Series:
    return (1 + net).cumprod() - 1


# ------------------------------------------------------------------ charts
def return_chart(daily: pd.DataFrame, sector: str) -> go.Figure:
    fig = go.Figure()
    for v, (label, color) in VARIANTS.items():
        curve = growth(daily[f"{sector}_{v}"].dropna())
        fig.add_scatter(x=curve.index, y=curve, name=label, mode="lines", line=dict(color=color, width=2),
                        hovertemplate="%{y:.1%}")
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    return style(fig, 400, hovermode="x unified", yaxis_tickformat=".0%")


def placebo_chart(sharpes: pd.Series, actual: float) -> go.Figure:
    fig, low = go.Figure(), actual - 0.05 * np.ceil((actual - sharpes.min()) / 0.05)
    for part, color, label in ((sharpes[sharpes < actual], "#C9CED1", "did worse"),
                               (sharpes[sharpes >= actual], OCHRE, "did as well or better")):
        fig.add_histogram(x=part, xbins=dict(start=low, size=0.05), marker_color=color,
                          name=f"Random sets that {label}", hovertemplate="Sharpe %{x}: %{y} sets<extra></extra>")
    fig.add_vline(x=actual, line=dict(color=PETROL, width=3), annotation_text=f" chosen pairs {actual:.2f}",
                  annotation_font_color=PETROL)
    return style(fig, 400, barmode="overlay", bargap=0.04, xaxis_title="Sharpe ratio", yaxis_title="Random sets",
                 legend_y=1.08)


def year_chart(daily: pd.DataFrame) -> go.Figure:
    sectors = [*UNIVERSES, "all"]
    part = daily[[f"{s}_static" for s in sectors]]
    years = (1 + part).groupby(part.index.year).prod() - 1
    z = years.T.to_numpy()[::-1]
    limit = np.abs(z).max()
    fig = go.Figure(go.Heatmap(
        x=[str(y) for y in years.index], y=[name(s) for s in sectors][::-1], z=z, zmin=-limit, zmax=limit, xgap=3,
        ygap=3, colorscale=[[0, OCHRE], [0.5, "#FFFFFF"], [1, PETROL]], showscale=False,
        text=[[pct(v) for v in row] for row in z], texttemplate="%{text}",
        hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    return style(fig, 330, xaxis=dict(side="top", type="category", dtick=1, showgrid=False),
                 yaxis_showgrid=False)


def interval_chart(groups: list[tuple[str, dict]]) -> go.Figure:
    """One row per dataset, with the original and the improved version one above the other."""
    fig = go.Figure()
    for key, label, color, dy in (("original", "Original", CHANCE, 0.15), ("chosen", "Improved", PETROL, -0.15)):
        rows = [pair[key] for _, pair in groups]
        s = np.array([r["sharpe"] for r in rows])
        lo, hi = (np.array([r[c] for r in rows]) for c in ("sharpe_lo", "sharpe_hi"))
        fig.add_scatter(x=s, y=len(groups) - 1 - np.arange(len(groups)) + dy, mode="markers", name=label,
                        marker=dict(color=color, size=11), customdata=np.c_[lo, hi],
                        error_x=dict(type="data", symmetric=False, array=hi - s, arrayminus=s - lo, thickness=2.5,
                                     width=0),
                        hovertemplate="Sharpe %{x:.2f} (%{customdata[0]:.2f} to %{customdata[1]:.2f})")
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    fig.add_hline(y=len(groups) - 1.5, line=dict(color=RULE, width=2))
    return style(fig, 380, xaxis_title="Sharpe ratio after costs, with 95% interval", yaxis=dict(
        tickvals=list(range(len(groups))), ticktext=[g[0] for g in reversed(groups)], showgrid=False))


def effect_chart(effect: dict) -> go.Figure:
    e = pd.Series(effect).rename(CHANGES).sort_values()
    fig = go.Figure(go.Bar(x=e, y=e.index, orientation="h", marker_color=[PETROL if v > 0 else OCHRE for v in e],
                           text=[f"{v:+.2f}" for v in e], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    return style(fig, 380, xaxis_visible=False, yaxis_showgrid=False, bargap=0.45,
                 xaxis_range=[e.min() * 1.3, max(e.max() * 2.5, 0.02)])


def zscore_chart(res: PairResult, cfg: Config) -> go.Figure:
    d, before = res.daily, res.daily["pos"].shift(1).fillna(0.0)
    fig = go.Figure()
    for level, label in ((cfg.entry_z, "open"), (cfg.exit_z, "close"), (cfg.stop_z, "give up")):
        for sign in (1, -1):
            fig.add_hline(y=sign * level, line=dict(color=CHANCE, width=1, dash="dash"), opacity=0.7,
                          annotation_text=f"{label} {sign * level:+g}", annotation_position="right",
                          annotation_font_color=CHANCE)
    fig.add_scatter(x=d.index, y=d["z"], name="Gap", mode="lines", line=dict(color=INK, width=1.2),
                    hovertemplate="%{y:.2f}")
    for label, mask, symbol, color in (
            (f"Buy {res.pair.y}, short {res.pair.x}", (d["pos"] == 1) & (before == 0), "triangle-up", PETROL),
            (f"Short {res.pair.y}, buy {res.pair.x}", (d["pos"] == -1) & (before == 0), "triangle-down", OCHRE),
            ("Close", (d["pos"] == 0) & (before != 0), "circle", CHANCE)):
        fig.add_scatter(x=d.index[mask], y=d["z"][mask], name=label, mode="markers", hovertemplate="%{y:.2f}",
                        marker=dict(symbol=symbol, color=color, size=11, line=dict(color="white", width=1.5)))
    return style(fig, 420, hovermode="x unified", yaxis_title="Gap, in standard deviations").update_layout(margin_r=90)


# ------------------------------------------------------------------ pages
def finding_page(s: dict) -> None:
    meta = s["summary"]["meta"]
    st.markdown(f"When two related stocks drift apart, a pairs trader buys the cheap one, shorts the expensive one "
                f"and waits for the gap to close. This study tested the idea on five US sectors from "
                f"{meta['start'][:4]} to {meta['end'][:4]}, over **{meta['trades']:,} trades**, always choosing pairs "
                "from past prices only.")
    sector = st.selectbox("Sector", ["all", *UNIVERSES], format_func=name)
    row, placebo = s["rows"].loc[(sector, "static")], s["summary"]["placebo"][sector]
    tiles = st.columns(4)
    tiles[0].metric("Return a year, after costs", pct(row["annual_return"]))
    tiles[1].metric("Sharpe ratio", f"{row['sharpe']:.2f}",
                    help="Return for the risk taken. Above 1 is usually called good; 0 means no reward for the risk.")
    tiles[2].metric("Worst fall", pct(row["max_drawdown"]))
    tiles[3].metric("Random pairs did as well", f"{placebo['p_value']:.0%} of the time",
                    help="Share of 1,000 sets of random same-sector pairs that matched or beat the chosen pairs.")
    st.info(f"The 95% interval for this Sharpe ratio is {row['sharpe_lo']:.2f} to {row['sharpe_hi']:.2f}. "
            + ("It includes zero, so the result could be luck."
               if row["sharpe_lo"] <= 0 <= row["sharpe_hi"] else "It excludes zero."))
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("Total return after costs")
        show(return_chart(s["daily"], sector))
    with right:
        st.subheader("Could random pairs do this?")
        show(placebo_chart(s["random"][sector], row["sharpe"]))
    st.subheader("Return each year, original strategy")
    show(year_chart(s["daily"]))


def exam_page(s: dict) -> None:
    ho, picked = s["holdout"], s["chosen"]["chosen"]
    new, luck, gain = s["exam"].loc[("both", "all", "chosen")], ho["placebo"]["both"]["all"], ho["gain"]
    kept = [CHANGES[k] for k, on in picked.items() if on]
    st.markdown("Try enough ideas on the same data and something will look good by luck. So the work was split in two.")
    v = s["versions"]
    seen = {"original": v.iloc[0], "chosen": v[(v[list(picked)] == list(picked.values())).all(axis=1)].iloc[0]}
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Step 1: improve it on data already seen")
        st.markdown(f"Five changes were tried in all {len(v)} combinations. A change was kept only if it helped on "
                    f"average. That left {len(kept)}, lifting the Sharpe ratio from {seen['original']['sharpe']:.2f} "
                    f"to {seen['chosen']['sharpe']:.2f}.")
        show(effect_chart(s["chosen"]["effect_on_sharpe"]))
        st.caption("Average effect of each change on the Sharpe ratio.")
    with right:
        st.subheader("Step 2: test it once on unseen data")
        st.markdown("The choice and a pass mark were published on GitHub first. Then it ran once, on the same sectors "
                    "from 2003 to 2014 and on five new sectors.")
        show(interval_chart([("Seen data", seen)] + [
            (label, {k: s["exam"].loc[(key, "all", k)] for k in seen}) for label, key in (
                ("Unseen: 2003-2014", "earlier years"), ("Unseen: new sectors", "new sectors"),
                ("All unseen data", "both"))]))
        st.caption("Dots are results. Lines are 95% intervals.")
    verdict = (f"On all unseen data the improved version had a Sharpe ratio of {new['sharpe']:.2f} "
               f"({new['sharpe_lo']:.2f} to {new['sharpe_hi']:.2f}), and random pairs did as well "
               f"{luck['p_value']:.0%} of the time.")
    if ho["passed"]:
        st.success(f"**It passed.** {verdict}")
    else:
        st.error(f"**It failed.** {verdict}")
    luck_note = ", so the gain could be luck" if gain["lo"] <= 0 <= gain["hi"] else ""
    st.markdown(f"It scored {gain['gain']:.2f} higher than the original, with a 95% interval of {gain['lo']:.2f} to "
                f"{gain['hi']:.2f}{luck_note}. It was not adjusted and run again, because that would turn the exam "
                "into more practice data.")


def method_page(s: dict) -> None:
    meta = s["summary"]["meta"]
    left, right = st.columns(2, gap="large")
    left.subheader("One cycle, repeated 24 times" if meta["periods"] == 24 else "One cycle, repeated")
    left.markdown(f"""
1. **Learn.** Take three years of prices for one sector.
2. **Choose.** Test every pair for cointegration, which means the gap between them tends to close. Keep the best five.
3. **Trade for six months.** Open when the gap is more than 2 standard deviations wide. Close when it is back near zero.
   Give up beyond 4, or after 40 days.
4. **Pay.** {meta['cost_bps']:g} basis points per side on both stocks, plus {meta['borrow_bps'] / 100:g}% a year to
   borrow the shorted one.
5. **Move forward six months** and start again.
""")
    right.subheader("What keeps it honest")
    right.markdown("""
- **No peeking.** Automatic tests rewrite future prices and check that no earlier trade changes.
- **A placebo.** Random pairs are traded with the same rules, to show what chance alone produces.
- **Ranges, not single numbers.** Every Sharpe ratio comes with a 95% interval.
- **One final exam**, with the pass mark published before it was run.
""")
    st.subheader("What it cannot tell you")
    st.markdown("""
- The stock lists hold companies that still trade today, which flatters the results.
- Costs are flat estimates. Real costs rise in a crisis.
- Only daily closing prices are used.
""")


def explore_page() -> None:
    st.markdown("Choose pairs on 2019 to 2022 prices, then trade them from 2023 until today. This is one test in one "
                "period, so treat a good number with suspicion.")
    controls = st.columns(4, gap="medium")
    sector = controls[0].selectbox("Sector", list(UNIVERSES), format_func=name, key="explore_sector")
    d = Config()
    entry = controls[1].slider("Open when the gap passes", 1.0, 3.0, d.entry_z, 0.25)
    stop = controls[2].slider("Give up when it passes", 3.25, 6.0, d.stop_z, 0.25)
    cost = controls[3].slider("Cost per side, basis points", 0.0, 30.0, d.cost_bps, 1.0)
    if (entry, stop, cost) != (d.entry_z, d.stop_z, d.cost_bps):
        st.caption("Changing these until the result looks good is called overfitting. "
                   "The final exam shows where it leads.")
    cfg = Config(universe=list(UNIVERSES[sector]), entry_z=entry, stop_z=stop, cost_bps=cost)
    try:
        prices = cached_prices(sector)
        result = run_pipeline(prices, cfg, use_ml=False, selection=cached_selection(sector, split(prices, cfg)[0]))
    except (RuntimeError, ValueError, OSError):
        st.error("Prices could not be downloaded from Yahoo Finance. Try again in a few minutes. "
                 "The other pages use saved results and still work.")
        return
    if not result.pairs:
        st.warning("No pair in this sector passed the tests for 2019 to 2022. Choose another sector.")
        return
    net, total = portfolio_returns(result.base), result.base_tbl.loc["PORTFOLIO"]
    lo, hi = sharpe_ci(net)
    tiles = st.columns(4)
    tiles[0].metric("Total return, after costs", pct(total["total_return"]))
    tiles[1].metric("Sharpe ratio", f"{total['sharpe']:.2f}", help=f"95% interval: {lo:.2f} to {hi:.2f}")
    tiles[2].metric("Trades", f"{total['trades']:.0f}")
    tiles[3].metric("Trades won", "none" if pd.isna(total["win_rate"]) else f"{total['win_rate']:.0%}")

    labels = [f"{p.y} and {p.x}" for p in result.pairs]
    chosen = st.selectbox("Pair", range(len(labels)), format_func=labels.__getitem__)
    res = result.base[chosen]
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.subheader("The gap, and when it was traded")
        show(zscore_chart(res, cfg))
    with right:
        st.subheader("Total return after costs")
        fig = go.Figure()
        for series, label, color in ((res.daily["net"], labels[chosen], OCHRE), (net, "All pairs together", PETROL)):
            fig.add_scatter(x=net.index, y=growth(series), name=label, mode="lines", line=dict(color=color, width=2),
                            hovertemplate="%{y:.1%}")
        fig.add_hline(y=0, line=dict(color=INK, width=1))
        show(style(fig, 420, hovermode="x unified", yaxis_tickformat=".0%"))
    table = result.base_tbl.drop("PORTFOLIO").reset_index(names="pair")
    table[["total_return", "max_drawdown", "win_rate"]] *= 100
    number = st.column_config.NumberColumn
    st.dataframe(table[["pair", "total_return", "sharpe", "max_drawdown", "trades", "win_rate"]], hide_index=True,
                 width="stretch", column_config={
                     "pair": "Pair", "total_return": number("Total return", format="%.1f%%"),
                     "sharpe": number("Sharpe ratio", format="%.2f"),
                     "max_drawdown": number("Worst fall", format="%.1f%%"), "trades": number("Trades", format="%d"),
                     "win_rate": number("Trades won", format="%.0f%%")})


def main() -> None:
    st.title("Pairs trading has no reliable edge after costs")
    links = st.columns([1, 1, 4])
    links[0].link_button("Read the report", f"{REPO}/blob/main/docs/Project_Report.pdf", width="stretch")
    links[1].link_button("See the code", REPO, width="stretch")
    # Not st.tabs: that would run every page at once, and make the first one wait for a price download.
    page = st.segmented_control("Page", PAGES, default=PAGES[0], key="page", label_visibility="collapsed") or PAGES[0]
    if page == PAGES[0]:
        finding_page(study())
    elif page == PAGES[1]:
        exam_page(study())
    elif page == PAGES[2]:
        method_page(study())
    else:
        explore_page()
    st.caption("By Shayan Ponnanna Malchira. For research and education, not investment advice.")


main()
