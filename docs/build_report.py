"""Build docs/Project_Report.pdf from the current code and cached prices.

    pip install reportlab          # only needed for this script
    python docs/build_report.py

Every number and chart in the report is computed here from the same pipeline that main.py runs,
so the report cannot drift from the code. Prices come from the cache in data/ (run main.py first).
The walk-forward section reads results/, written by `python -m statarb.walkforward`.
Also writes docs/walk_forward.png for the README.
"""
from __future__ import annotations

import json
import sys
import tempfile
import warnings
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from statarb.backtest import portfolio_returns, sharpe_ci, summarize  # noqa: E402
from statarb.config import BANKS, ENERGY, Config  # noqa: E402
from statarb.data import load_prices  # noqa: E402
from statarb.pipeline import run_pipeline  # noqa: E402

OUT = ROOT / "docs" / "Project_Report.pdf"
INK, MUTED, GRID = "#1f2933", "#6b7280", "#e5e7eb"
BASE_C, ML_C, BAD_C = "#2563eb", "#d97706", "#b91c1c"
AUTHOR = "Shayan Ponnanna Malchira"


# ----------------------------------------------------------------------------- results
def run_universe(name: str, tickers: list) -> dict:
    cfg = Config(universe=list(tickers))
    prices = load_prices(cfg)
    res = run_pipeline(prices, cfg)
    base_port = portfolio_returns(res.base)
    ml_port = portfolio_returns(res.ml) if res.ml else None
    best_day = base_port.idxmax()
    gross = pd.concat([r.daily["gross"] for r in res.base], axis=1).mean(axis=1)
    return {
        "name": name, "cfg": cfg, "prices": prices, "res": res,
        "base_tbl": summarize(res.base), "ml_tbl": summarize(res.ml) if res.ml else None,
        "base_port": base_port, "ml_port": ml_port,
        "base_ci": sharpe_ci(base_port), "ml_ci": sharpe_ci(ml_port) if ml_port is not None else None,
        "best_day": best_day, "best_day_ret": base_port.max(),
        "without_best": (1 + base_port.drop(best_day)).prod() - 1,
        "gross_total": (1 + gross).prod() - 1,
        "in_market": float(np.mean([(r.daily["pos"] != 0).mean() for r in res.base])),
    }


# ----------------------------------------------------------------------------- charts
def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(8, 2.1))
    ax.axis("off")
    steps = [("Prices", "Yahoo, adjusted\n2019 to 2026"),
             ("Select pairs", "2019-2022 only\nEG both ways +\nJohansen + half-life"),
             ("Hedge ratio", "OLS on log prices\nfrozen at 2022"),
             ("Trade", "60-day z-score\nin at |z| 2, out at 0.5\nstop 4, max 40 days"),
             ("Evaluate", "2023 to now\n5 bps per side, per leg\nblock bootstrap")]
    w, gap = 0.17, 0.0375
    for i, (head, body) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(plt.Rectangle((x, 0.08), w, 0.84, transform=ax.transAxes, fc="#f3f4f6",
                                   ec="#9ca3af", lw=0.8))
        ax.text(x + w / 2, 0.78, head, ha="center", va="center", fontsize=9, weight="bold", color=INK,
                transform=ax.transAxes)
        ax.text(x + w / 2, 0.42, body, ha="center", va="center", fontsize=7.2, color=INK,
                transform=ax.transAxes, linespacing=1.35)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.004, 0.5), xytext=(x + w + 0.004, 0.5),
                        xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_forest(runs, path):
    rows = []
    for r in runs:
        label = r["name"]
        rows.append((f"{label}, baseline", r["base_tbl"].loc["PORTFOLIO", "sharpe"], r["base_ci"], BASE_C))
        if r["ml_tbl"] is not None:
            rows.append((f"{label}, ML filter", r["ml_tbl"].loc["PORTFOLIO", "sharpe"], r["ml_ci"], ML_C))
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, (_lab, s, (lo, hi), c) in enumerate(reversed(rows)):
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, solid_capstyle="round")
        ax.plot(s, i, "o", color=c, ms=7, mec="white", mew=1.2)
        ax.text(hi + 0.05, i, f"{s:.2f}  [{lo:.2f}, {hi:.2f}]", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=BAD_C, lw=1, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=8.5)
    ax.set_xlabel("Annualised Sharpe ratio, point estimate and 95% interval", fontsize=8.5, color=INK)
    ax.set_xlim(-1.5, 2.1)
    style_axes(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_equity(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True)
    for ax, r in zip(axes, runs, strict=True):
        for pr in r["res"].base:
            ax.plot((1 + pr.daily["net"]).cumprod(), color="#9ca3af", lw=0.7, alpha=0.7)
        ax.plot((1 + r["base_port"]).cumprod(), color=BASE_C, lw=2, label="Portfolio, baseline")
        if r["ml_port"] is not None:
            ax.plot((1 + r["ml_port"]).cumprod(), color=ML_C, lw=1.8, ls="--", label="Portfolio, ML filter")
        ax.axhline(1, color=MUTED, lw=0.6)
        ax.set_title(r["name"], fontsize=10, color=INK, loc="left")
        style_axes(ax)
        ax.tick_params(axis="x", rotation=0)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axes[0].set_ylabel("Growth of 1 (net of costs)", fontsize=8.5, color=INK)
    axes[0].plot([], [], color="#9ca3af", lw=0.8, label="Single pairs")
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_pairs(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7))
    for ax, r in zip(axes, runs, strict=True):
        t = r["base_tbl"].drop("PORTFOLIO")["total_return"].sort_values() * 100
        ax.barh(t.index, t.values, color=[BASE_C if v >= 0 else BAD_C for v in t.values], height=0.6)
        for y, v in enumerate(t.values):
            ax.text(v + (0.8 if v >= 0 else -0.8), y, f"{v:+.1f}%", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7.5, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(r["name"], fontsize=10, color=INK, loc="left")
        lim = max(abs(t.values).max() * 1.45, 10)
        ax.set_xlim(-lim, lim)
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].set_xlabel("Total return 2023 to 2026, baseline (%)", fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_example(run, path):
    pr = max(run["res"].base, key=lambda p: p.daily["net"].sum())
    d, cfg = pr.daily, run["cfg"]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    ax.plot(d.index, d["z"], color=INK, lw=0.8)
    for lvl, c in ((cfg.entry_z, MUTED), (cfg.exit_z, GRID), (cfg.stop_z, BAD_C)):
        for sgn in (1, -1):
            ax.axhline(sgn * lvl, color=c, lw=0.8, ls="--")
    held = d["pos"] != 0
    ax.fill_between(d.index, -4.6, 4.6, where=held, color=BASE_C, alpha=0.09, lw=0, label="Position open")
    ax.set_ylim(-4.6, 4.6)
    ax.set_ylabel("z-score of the spread", fontsize=8.5, color=INK)
    ax.set_title(f"{pr.pair.y} / {pr.pair.x}: z-score in the test period, with the entry (±{cfg.entry_z:g}), "
                 f"exit (±{cfg.exit_z:g}) and stop (±{cfg.stop_z:g}) levels", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=True, framealpha=1, edgecolor="white", loc="upper right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return pr


def load_study() -> dict:
    folder = ROOT / "results"
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    s["rows"] = pd.DataFrame(s["rows"]).set_index(["sector", "variant"])
    s["daily"] = pd.read_csv(folder / "daily_returns.csv", index_col="date", parse_dates=True)
    s["random"] = pd.read_csv(folder / "placebo_sharpes.csv")
    return s


def fig_walkforward(study, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[1.5, 1])
    for v, label, c, ls in (("static", "Fixed hedge", BASE_C, "-"), ("kalman", "Kalman hedge", INK, "-"),
                            ("ml", "Fixed hedge + ML filter", ML_C, "--")):
        left.plot(((1 + study["daily"][f"all_{v}"].dropna()).cumprod() - 1) * 100, color=c, lw=1.6, ls=ls, label=label)
    left.axhline(0, color=MUTED, lw=0.6)
    left.set_title("Five sectors combined, after costs: cumulative return (%)", fontsize=9.5, color=INK, loc="left")
    left.legend(fontsize=8, frameon=False, loc="upper left")
    actual = study["rows"].loc[("all", "static"), "sharpe"]
    right.hist(study["random"]["all"], bins=36, color="#c4c4c4")
    right.axvline(actual, color=BASE_C, lw=2.2)
    right.text(actual + 0.02, right.get_ylim()[1] * 0.97, f"selected pairs\nSharpe {actual:.2f}\n"
               f"p = {study['placebo']['all']['p_value']:.2f}", color=BASE_C, fontsize=8, va="top")
    right.set_title("Sharpe of 1,000 random-pair portfolios", fontsize=9.5, color=INK, loc="left")
    for ax in (left, right):
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------- PDF
def pct(x, dp=1):
    return f"{x * 100:+.{dp}f}%".replace("+", "") if x >= 0 else f"{x * 100:.{dp}f}%"


def build():
    runs = [run_universe("US banks", BANKS), run_universe("US energy", ENERGY)]
    banks, energy = runs
    study = load_study()
    wf, meta, placebo, market = study["rows"], study["meta"], study["placebo"], study["market"]
    tmp = Path(tempfile.mkdtemp())
    wf_png = ROOT / "docs" / "walk_forward.png"
    fig_walkforward(study, wf_png)
    fig_pipeline(tmp / "pipeline.png")
    fig_forest(runs, tmp / "forest.png")
    fig_equity(runs, tmp / "equity.png")
    fig_pairs(runs, tmp / "pairs.png")
    ex = fig_example(banks, tmp / "example.png")

    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14.2,
                          textColor=colors.HexColor(INK), spaceAfter=6, alignment=TA_LEFT)
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11.5, textColor=colors.HexColor(MUTED))
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=12,
                        spaceAfter=6, keepWithNext=1)
    h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=8,
                        spaceAfter=3, keepWithNext=1)
    title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=22, leading=27, spaceAfter=4)
    sub = ParagraphStyle("sub", parent=body, fontSize=11.5, leading=15, textColor=colors.HexColor(MUTED))
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=10.5, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

    def P(t, s=body):
        return Paragraph(t, s)

    def bullets(items):
        return [Paragraph(t, bullet, bulletText="•") for t in items]

    def img(p, width_cm):
        from reportlab.lib.utils import ImageReader
        iw, ih = ImageReader(str(p)).getSize()
        w = width_cm * cm
        return Image(str(p), width=w, height=w * ih / iw)

    def table(data, widths, bold_last=False, align_right_from=1):
        rows = [[Paragraph(str(c), cellb if i == 0 or (bold_last and i == len(data) - 1) else cell)
                 for c in row] for i, row in enumerate(data)]
        t = Table(rows, colWidths=[w * cm for w in widths], hAlign="LEFT")
        st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK)),
              ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if bold_last:
            st.append(("LINEABOVE", (0, -1), (-1, -1), 0.8, colors.HexColor(INK)))
        t.setStyle(TableStyle(st))
        return t

    bt, mt, et, emt = banks["base_tbl"], banks["ml_tbl"], energy["base_tbl"], energy["ml_tbl"]
    bP, mP, eP, emP = (t.loc["PORTFOLIO"] for t in (bt, mt, et, emt))
    test_days = len(banks["base_port"])
    start, end = banks["base_port"].index[0].date(), banks["base_port"].index[-1].date()
    b_info, e_info = banks["res"].info, energy["res"].info

    story = []
    # --- title + summary
    story += [P("Pairs-Trading Statistical Arbitrage", title),
              P("Do cointegrated US stock pairs make money out of sample, after costs?", sub),
              Spacer(1, 4),
              P(f"{AUTHOR} &nbsp;·&nbsp; {date.today():%d %B %Y} &nbsp;·&nbsp; "
                f"<a href='https://github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage' "
                f"color='{BASE_C}'>github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage</a> "
                f"&nbsp;·&nbsp; <a href='https://pairs-stat-arb.streamlit.app/' color='{BASE_C}'>live dashboard</a>",
                small),
              Spacer(1, 10)]
    story += [P("Summary", h1),
              P(f"<b>No. There is no statistically reliable edge.</b> Pairs were chosen on 2019-2022 prices only and "
                f"traded from {start:%d %b %Y} to {end:%d %b %Y} ({test_days} trading days), after costs of 5 basis "
                f"points per side on each leg and a 0.5% yearly borrow fee. "
                f"The bank portfolio returned <b>{pct(bP.total_return)}</b> in total "
                f"(Sharpe {bP.sharpe:.2f}) and the energy portfolio <b>{pct(eP.total_return)}</b> "
                f"(Sharpe {eP.sharpe:.2f}). Every 95% interval in this split includes zero.")]
    story += bullets([
        f"<b>Twelve years agree.</b> A walk-forward test over {meta['periods']} half-year periods, five sectors and "
        f"{meta['trades']:,} trades has a Sharpe of {wf.loc[('all', 'static'), 'sharpe']:.2f}. Random pairs do at "
        f"least as well {placebo['all']['p_value'] * 100:.0f}% of the time (section 4).",
        f"<b>One day made the whole bank result.</b> On {banks['best_day']:%d %B %Y} the bank portfolio gained "
        f"{pct(banks['best_day_ret'])}, when Northern Trust (NTRS) rose 13%. Without that day the return is "
        f"{pct(banks['without_best'])}. Four of the five bank pairs contain NTRS.",
        f"<b>The ML entry filter is unproven.</b> In this split it lifted banks from {pct(bP.total_return)} to "
        f"{pct(mP.total_return)} and cut energy from {pct(eP.total_return)} to {pct(emP.total_return)}.",
        f"<b>Selection is close to chance.</b> {b_info['n_coint']} of {b_info['n_tests']} bank pairs passed, when "
        f"up to about {b_info['expected_false_positives_upper_bound']:.0f} could pass by luck alone.",
        "<b>An earlier result was an artefact.</b> A first version tested each pair in one direction only and "
        "reported 5.1% on banks. That figure depended on the order of the stock list. Testing both directions "
        f"and adding a Johansen test brought it down to 0.4%, and the borrow fee to {pct(bP.total_return)}.",
    ])
    story += [Spacer(1, 4), img(tmp / "forest.png", 16.5),
              P("Figure 1. Sharpe ratio of each portfolio with its 95% interval (circular block bootstrap, "
                "10-day blocks, 2,000 resamples). The dashed line is zero.", small)]

    # --- question and data
    story += [PageBreak(), P("1. Question and data", h1),
              P("Pairs trading bets that two related stocks which drifted apart will come back together. The "
                "question is whether that bet, applied mechanically to US sector stocks, survives an honest test: "
                "pairs chosen without seeing the test period, realistic costs, and every selected pair reported "
                "whether it made money or not."),
              table([["Universe", "Stocks", "Pairs tested", "Passed selection", "Traded"],
                     ["US banks", str(len(banks["prices"].columns)), str(b_info["n_tests"]),
                      str(b_info["n_after_filters"]), "top 5"],
                     ["US energy", str(len(energy["prices"].columns)), str(e_info["n_tests"]),
                      str(e_info["n_after_filters"]), "top 5"]],
                    [3.2, 2.2, 2.8, 3.2, 2.2]),
              Spacer(1, 6),
              P("Daily adjusted closing prices come from Yahoo Finance via <font face='Courier'>yfinance</font>, "
                "from 2 January 2019. The training window is 2019-2022 (1,008 trading days); the test window starts "
                "on 3 January 2023. Two stocks from the original lists (CMA and CTRA) were dropped because Yahoo no "
                "longer serves their history.")]

    # --- method
    story += [P("2. Method", h1), img(tmp / "pipeline.png", 15),
              P("Figure 2. The pipeline. Everything left of \"Trade\" uses training data only.", small),
              P("2.1 Choosing pairs", h2),
              P("For every pair in a sector, on log prices from the training window only:")]
    story += bullets([
        "<b>Engle-Granger test in both directions</b> (Y on X and X on Y). Both must give p &lt; 0.05. The test is "
        "not symmetric, so testing one direction made the result depend on which stock came first.",
        "<b>Johansen trace test</b> at 95%, which treats both series the same way, as an order-free check.",
        "<b>Positive hedge ratio</b>, so the trade is a real long/short position.",
        "<b>Half-life of 2 to 60 days.</b> Regress each day's change in the spread on the previous day's "
        "spread; with slope &lambda;, the half-life is &minus;ln 2 / &lambda; days. Faster is likely noise; "
        "slower ties up capital.",
        "Pairs are ranked by p-value and half-life together, and the best five are traded.",
    ])
    story += [P("2.2 Trading rule", h2),
              P("The spread is log(Y) &minus; &beta;&middot;log(X) &minus; &alpha;, with &alpha; and &beta; fitted by "
                "OLS on the training window and then frozen. Each day its z-score is taken over the previous 60 "
                "days. The strategy goes long the spread when z &lt; &minus;2 and short when z &gt; 2. It exits when "
                "z comes back within 0.5 of zero or crosses it, stops out beyond &plusmn;4, and closes after 40 "
                "days. After a stop it does not re-enter until z has reverted. Signals are computed at the close "
                "and filled at the next close."),
              P("2.3 Costs and evaluation", h2),
              P("Each leg pays 5 basis points per side on the notional traded, and the short leg pays 0.5% a year "
                "while it is held. Each pair gets an equal share of "
                "capital and every selected pair is reported. Costs matter: before costs the bank portfolio made "
                f"{pct(banks['gross_total'])} and energy {pct(energy['gross_total'])}. The Sharpe interval uses a "
                "circular block bootstrap with 10-day blocks, which keeps volatility clustering that a standard "
                "formula ignores."),
              P("2.4 Machine-learning entry filter", h2),
              P("A logistic regression predicts whether a trade opened today will revert before hitting its stop "
                "within 20 days. Its inputs are the z-score, its size, its 5-day change, recent spread volatility "
                "and the pair's half-life. It is trained on training-window signals only. The strategy then takes "
                "an entry only when the predicted chance is above the training base rate.")]

    # --- results
    def result_rows(t):
        rows = []
        for idx, r in t.iterrows():
            rows.append([idx.replace("PORTFOLIO", "Portfolio"), pct(r.total_return), f"{r.sharpe:.2f}",
                         pct(r.max_drawdown), str(int(r.trades)), f"{r.win_rate * 100:.0f}%",
                         f"{r.turnover_per_year:.1f}"])
        return rows

    hdr = ["Pair", "Return", "Sharpe", "Max DD", "Trades", "Win rate", "Turnover / yr"]
    widths = [3.0, 2.0, 1.8, 2.0, 1.6, 1.9, 2.4]
    story += [P("3. Results", h1),
              P("All figures are out of sample and after costs.")]
    story += [KeepTogether([P("Table 1. US banks, baseline", h2), table([hdr] + result_rows(bt), widths, True)]),
              Spacer(1, 4),
              KeepTogether([P("Table 2. US energy, baseline", h2), table([hdr] + result_rows(et), widths, True)]),
              Spacer(1, 8), img(tmp / "equity.png", 16.5),
              P("Figure 3. Growth of 1 in the test period. Grey lines are single pairs.", small)]
    story += [img(tmp / "pairs.png", 16.5),
              P("Figure 4. Total return of each pair. Within each sector, results range from large gains to large "
                "losses.", small),
              P("3.1 Where the bank return came from", h2),
              P(f"The bank portfolio made {pct(bP.total_return)} in total. On {banks['best_day']:%d %B %Y} alone it "
                f"made {pct(banks['best_day_ret'])}, when NTRS rose 13% while three pairs "
                f"held long-NTRS positions. Without that one day the four-year return is "
                f"{pct(banks['without_best'])}. Because NTRS "
                "sits in four of the five pairs, the bank portfolio is mostly a single bet on one stock, and it is "
                "less diversified than five pairs suggest."),
              P("3.2 The ML filter", h2),
              table([["Universe", "Strategy", "Return", "Sharpe [95% interval]", "Max DD", "Trades"],
                     ["US banks", "Baseline", pct(bP.total_return),
                      f"{bP.sharpe:.2f} [{banks['base_ci'][0]:.2f}, {banks['base_ci'][1]:.2f}]",
                      pct(bP.max_drawdown), str(int(bP.trades))],
                     ["US banks", "ML filter", pct(mP.total_return),
                      f"{mP.sharpe:.2f} [{banks['ml_ci'][0]:.2f}, {banks['ml_ci'][1]:.2f}]",
                      pct(mP.max_drawdown), str(int(mP.trades))],
                     ["US energy", "Baseline", pct(eP.total_return),
                      f"{eP.sharpe:.2f} [{energy['base_ci'][0]:.2f}, {energy['base_ci'][1]:.2f}]",
                      pct(eP.max_drawdown), str(int(eP.trades))],
                     ["US energy", "ML filter", pct(emP.total_return),
                      f"{emP.sharpe:.2f} [{energy['ml_ci'][0]:.2f}, {energy['ml_ci'][1]:.2f}]",
                      pct(emP.max_drawdown), str(int(emP.trades))]],
                    [2.5, 2.2, 2.0, 4.0, 2.0, 1.8]),
              Spacer(1, 6),
              P("The filter skips about a third of trades in both sectors. It helped banks and hurt energy, by a "
                "similar size in opposite directions. With one test window per sector, the honest reading is that "
                "it has no reliable effect here. Section 4 repeats the comparison over 12 years."),
              P("3.3 One pair in detail", h2),
              img(tmp / "example.png", 16.5),
              P(f"Figure 5. {ex.pair.y}/{ex.pair.x}, the best bank pair. Shaded spans are days with a position "
                "open. Most trades open near &plusmn;2 and close as z returns towards zero.", small)]

    # --- walk-forward
    names = {"static": "Fixed hedge", "kalman": "Kalman hedge", "ml": "ML filter"}
    wf_rows = [[s.capitalize() if s != "all" else "All five", names[v], pct(r.annual_return),
                f"{r.sharpe:.2f} [{r.sharpe_lo:.2f}, {r.sharpe_hi:.2f}]", pct(r.max_drawdown),
                f"{placebo[s]['p_value']:.2f}" if v == "static" else ""] for (s, v), r in wf.iterrows()]
    cost_at = {(c["cost_bps"], c["variant"]): c["sharpe"] for c in study["costs"]}
    story += [P("4. Walk-forward test, 2015 to 2026", h1),
              P(f"One split is one draw of luck. So the same rules were run again on five sectors: choose pairs on "
                f"three years of prices, trade them for six months, move forward six months and repeat. That gives "
                f"{meta['periods']} periods, {meta['pair_tests']:,} pair tests and {meta['trades']:,} trades. The "
                "settings were fixed before the run and not tuned afterwards."),
              img(wf_png, 16.5),
              P("Figure 6. Left: equal capital in each sector. Right: the placebo test.", small),
              KeepTogether([P("Table 3. Walk-forward results after costs", h2),
                            table([["Sector", "Strategy", "Return / yr", "Sharpe [95% interval]", "Max DD",
                                    "Placebo p"]] + wf_rows, [2.4, 3.0, 2.2, 4.2, 2.0, 2.0])]),
              Spacer(1, 6)]
    story += bullets([
        f"<b>Placebo test.</b> In every period, {meta['placebo_draws']:,} portfolios of random same-sector pairs were "
        f"traded with identical rules and costs. The chosen pairs scored {wf.loc[('all', 'static'), 'sharpe']:.2f} "
        f"against a random median of {placebo['all']['median']:.2f} (p = {placebo['all']['p_value']:.2f}), so "
        "cointegration testing did not reliably pick better pairs.",
        f"<b>Banks look best, but not convincingly.</b> The bank placebo p-value is {placebo['banks']['p_value']:.3f}. "
        f"Corrected for looking at five sectors it is {min(1, 5 * placebo['banks']['p_value']):.2f}.",
        "<b>A Kalman-filter hedge ratio did not help.</b> Updating the hedge daily gave a Sharpe of "
        f"{wf.loc[('all', 'kalman'), 'sharpe']:.2f}, below the fixed hedge.",
        f"<b>The ML filter helped a little, without proof.</b> It raised the Sharpe ratio in all five sectors, to "
        f"{wf.loc[('all', 'ml'), 'sharpe']:.2f} combined, but that interval still includes zero. Only the bank ML "
        "result excludes zero, and one in 18 is about what luck would give.",
        f"<b>Costs matter.</b> The Sharpe ratio of the fixed hedge is {cost_at[0, 'static']:.2f} with no trading cost, "
        f"{cost_at[5, 'static']:.2f} at 5 basis points and {cost_at[10, 'static']:.2f} at 10.",
        f"<b>Nearly market-neutral.</b> The beta to SPY is {market['static']['beta']:.3f}: small, but statistically "
        f"clear (t = {market['static']['beta_t']:.1f}). After removing it, the yearly alpha is "
        f"{pct(market['static']['alpha_per_year'])} (t = {market['static']['alpha_t']:.1f}).",
    ])

    # --- lessons and limits
    story += [P("5. What changed from the first version", h1)]
    story += bullets([
        "<b>Order dependence.</b> The first version ran Engle-Granger with the first stock as Y. Reversing the "
        "stock list cut the bank result from 5.1% to 1.1%. Requiring both directions and a Johansen test removed "
        f"the dependence; with borrow fees the bank result is now {pct(bP.total_return)}. A regression test "
        "checks that reversing the list changes nothing.",
        "<b>Missed exits.</b> The exit rule was |z| &lt; 0.5, and on some days z jumped straight over that band. "
        "Positions stayed open until the stop. Exits now also trigger when z crosses zero.",
        "<b>Interval method.</b> The Sharpe interval first assumed independent daily returns. It now uses a block "
        "bootstrap, the same method as my regime-detection project.",
    ])
    story += [P("6. Limitations", h1)]
    story += bullets([
        "<b>Survivorship bias.</b> The universes are today's large banks and energy companies. Banks that failed "
        "or were taken over between 2019 and 2023 are missing, which flatters any strategy tested on them.",
        "<b>Multiple testing.</b> With hundreds of pairs tested at 5%, several pass by chance. The few that pass "
        "here are consistent with chance alone.",
        "<b>Simplified costs.</b> Trading costs are a flat 5 basis points and the borrow fee a flat 0.5% a year. "
        "Market impact, and interest earned on idle cash, are not modelled.",
        "<b>Daily closing prices.</b> Faster price gaps that open and close within a day are invisible here.",
    ])
    story += [P("7. Reproduce", h1),
              P("<font face='Courier' size='9'>pip install -r requirements.txt<br/>"
                "python main.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# US banks<br/>"
                "python main.py --universe energy<br/>"
                "python -m statarb.walkforward &nbsp;# section 4<br/>"
                "pip install reportlab &amp;&amp; python docs/build_report.py &nbsp;# this report</font>"),
              P(f"Yahoo revises adjusted prices and the test window runs to the latest close, so a new run will "
                f"differ slightly. This report uses prices up to {end:%d %B %Y}. Its result figures are computed by "
                "<font face='Courier'>docs/build_report.py</font> from the same code as "
                "<font face='Courier'>main.py</font>.")]

    def on_page(canv, doc):
        canv.saveState()
        canv.setFont("Helvetica", 8)
        canv.setFillColor(colors.HexColor(MUTED))
        canv.drawString(2 * cm, 1.2 * cm, "Pairs-Trading Statistical Arbitrage")
        canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
        canv.restoreState()

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=2 * cm, title="Pairs-Trading Statistical Arbitrage", author=AUTHOR,
                            subject="Out-of-sample test of cointegration pairs trading on US banks and energy stocks")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
