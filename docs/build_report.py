"""Build docs/Project_Report.pdf, plus the two charts the README uses.

    pip install -r requirements-dev.txt
    python docs/build_report.py

Result figures come from results/ (written by statarb.walkforward and statarb.holdout) and from the same pipeline that
main.py runs, so they cannot drift from the code. Only the history of old faults is typed by hand.

Design: two inks, one per side of a pair. Petrol is the first stock, the strategy and gains. Ochre is the
second stock, the alternative and losses. Grey is chance. Headings hang in the left margin, text sits right.
"""
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import font_source_sans_pro  # noqa: E402
import font_source_serif_pro  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from reportlab.lib.colors import HexColor  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    CondPageBreak,
    Flowable,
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

from statarb.backtest import portfolio_returns, sharpe_ci  # noqa: E402
from statarb.config import BANKS, ENERGY, UNIVERSES, Config  # noqa: E402
from statarb.data import load_prices  # noqa: E402
from statarb.pipeline import run_pipeline  # noqa: E402

DOCS = ROOT / "docs"
REPO = "github.com/shayanponnannamalchira/pairs_trading_statistical_arbitrage"
AUTHOR = "Shayan Ponnanna Malchira"
INK, PETROL, OCHRE, CHANCE, RULE, MIST = "#1C2430", "#005F73", "#C27700", "#8A949B", "#D5DBDE", "#DCE8EA"
VARIANT = {"static": ("Fixed hedge", PETROL), "ml": ("With ML filter", OCHRE), "kalman": ("Kalman hedge", CHANCE)}
SECTORS = [*UNIVERSES, "all"]
CHANGE_NAMES = {"distance": "Distance method", "many": "Up to 20 pairs", "no_stop": "No stop-loss",
                "inverse_vol": "Calmer pairs get more", "ml": "ML filter"}
PICTURE_FROM = "2024-10-01"          # the cover chart shows recent trades only, so single gaps are visible

LEFT, TEXT_X, RIGHT = 1.8 * cm, 5.6 * cm, 1.8 * cm          # margin column | text column
HANG, TEXT_W = TEXT_X - LEFT, A4[0] - TEXT_X - RIGHT
FULL_W = HANG + TEXT_W


def label(sector: str) -> str:
    return "All five" if sector == "all" else sector.capitalize()


def pct(x: float, dp: int = 1) -> str:
    return num(x * 100, dp) + "%"


def num(x: float, dp: int = 2) -> str:
    return f"{round(x, dp) + 0.0:.{dp}f}".replace("-", "\u2212")     # + 0.0 turns -0.0 into 0.0


def register_fonts() -> None:
    for prefix, module, faces in (("Serif", font_source_serif_pro, ("Regular", "It", "Semibold")),
                                  ("Sans", font_source_sans_pro, ("Regular", "It", "Semibold"))):
        folder, family = Path(module.__file__).parent / "files", f"Source{prefix}Pro"
        for face in faces:
            path = str(folder / f"{family}-{face}.ttf")
            pdfmetrics.registerFont(TTFont(f"{prefix}-{face}", path))
            font_manager.fontManager.addfont(path)
        pdfmetrics.registerFontFamily(f"{prefix}-Regular", normal=f"{prefix}-Regular", bold=f"{prefix}-Semibold",
                                      italic=f"{prefix}-It", boldItalic=f"{prefix}-Semibold")
    plt.rcParams.update({
        "font.family": "Source Sans Pro", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": CHANCE, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 9.5, "axes.titleweight": 600, "axes.titlelocation": "left", "axes.titlepad": 8,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": RULE, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220})


# ------------------------------------------------------------------ results
def load_study() -> dict:
    folder = ROOT / "results"
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    s["rows"] = pd.DataFrame(s["rows"]).set_index(["sector", "variant"])
    s["daily"] = pd.read_csv(folder / "daily_returns.csv", index_col="date", parse_dates=True)
    s["random"] = pd.read_csv(folder / "placebo_sharpes.csv")
    s["cost"] = pd.DataFrame(s["costs"]).pivot(index="cost_bps", columns="variant", values="sharpe")
    s["versions"] = pd.read_csv(folder / "versions.csv")
    s["chosen"] = json.loads((folder / "chosen.json").read_text(encoding="utf-8"))
    s["holdout"] = json.loads((folder / "holdout.json").read_text(encoding="utf-8"))
    s["exam"] = pd.DataFrame(s["holdout"]["rows"]).set_index(["set", "sector", "version"])
    return s


def run_split(tickers: list) -> dict:
    cfg = Config(universe=list(tickers))
    prices = load_prices(cfg)
    res = run_pipeline(prices, cfg)
    net = portfolio_returns(res.base)
    return {"cfg": cfg, "prices": prices, "res": res, "net": net, "ci": sharpe_ci(net),
            "ml_ci": sharpe_ci(portfolio_returns(res.ml))}


# ------------------------------------------------------------------ charts
def save(fig, path: Path) -> Path:
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def end_labels(ax, items: list[tuple[float, str, str]], x, gap: float) -> None:
    """Name each line at its right end, nudged apart so the names never overlap."""
    placed = -np.inf
    for y, text, color in sorted(items):
        placed = max(y, placed + gap)
        ax.annotate(text, (x, placed), xytext=(5, 0), textcoords="offset points", va="center", color=color,
                    weight=600, annotation_clip=False)


def chart_pair(split: dict, path: Path) -> tuple[Path, object]:
    """The picture of the whole idea: one stock, the price its partner implies, and the gap being traded."""
    r = max(split["res"].base, key=lambda p: p.daily["net"].sum())
    p, d = r.pair, r.daily
    px = split["prices"].loc[d.index]
    # Show the gap the rules see: measured from the trailing 60-day average, not from the 2022 fit.
    spread = d["spread"]
    centre = (np.log(split["prices"][p.y]) - p.beta * np.log(split["prices"][p.x]) - p.alpha)
    centre = centre.rolling(split["cfg"].z_window).mean().loc[d.index]
    recent = d.index >= PICTURE_FROM
    d, px, spread, centre = d[recent], px[recent], spread[recent], centre[recent]
    implied = px[p.y] / np.exp(spread - centre)
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    held = (d["pos"] != 0) | (d["pos"].shift(1) != 0)
    ax.fill_between(d.index, px[p.y], implied, color=CHANCE, alpha=0.25, lw=0)
    ax.fill_between(d.index, px[p.y], implied, where=held, color=PETROL, alpha=0.32, lw=0)
    ax.plot(implied, color=OCHRE, lw=1.1)
    ax.plot(px[p.y], color=PETROL, lw=1.1)
    ax.set_ylabel("US dollars, dividend-adjusted")
    ax.margins(x=0)
    end_labels(ax, [(px[p.y].iloc[-1], f"{p.y} price", PETROL), (implied.iloc[-1], f"implied by {p.x}", OCHRE)],
               d.index[-1], np.ptp(ax.get_ylim()) * 0.07)
    fig.subplots_adjust(left=0.075, right=0.855, top=0.98, bottom=0.06)
    return save(fig, path), r


def chart_walk_forward(study: dict, path: Path) -> Path:
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(7.4, 4.0), width_ratios=[1.65, 1])
    ends = []
    for v in ("kalman", "ml", "static"):
        name, color = VARIANT[v]
        curve = ((1 + study["daily"][f"all_{v}"].dropna()).cumprod() - 1) * 100
        ax.plot(curve, color=color, lw=1.2)
        ends.append((curve.iloc[-1], name, color))
    ax.axhline(0, color=INK, lw=0.6)
    ax.margins(x=0)
    end_labels(ax, ends, curve.index[-1], np.ptp(ax.get_ylim()) * 0.07)
    ax.set_title("Total return after costs, %")
    actual, p = study["rows"].loc[("all", "static"), "sharpe"], study["placebo"]["all"]["p_value"]
    sharpes = study["random"]["all"]
    edges = np.r_[np.arange(actual, sharpes.min() - 0.05, -0.05)[::-1],
                  np.arange(actual, sharpes.max() + 0.05, 0.05)[1:]]
    _, bins, bars = hist.hist(sharpes, bins=edges, color=CHANCE, alpha=0.45, edgecolor="white", lw=0.5)
    for left, bar in zip(bins, bars, strict=False):
        if left >= actual - 1e-9:
            bar.set(facecolor=OCHRE, alpha=0.75)
    top = hist.get_ylim()[1]
    hist.axvline(actual, color=PETROL, lw=1.6)
    hist.set_ylim(0, top * 1.22)
    hist.text(actual - 0.03, top * 1.19, f"chosen pairs\n{num(actual)}", color=PETROL, weight=600, va="top", ha="right")
    hist.text(actual + 0.04, top * 1.19, f"{p:.0%} of random\nsets did as well", color=OCHRE, weight=600, va="top")
    hist.set_yticks([])
    hist.grid(False)
    hist.spines["left"].set_visible(False)
    hist.set_title("Sharpe ratio of 1,000 random-pair sets")
    fig.subplots_adjust(left=0.04, right=0.985, top=0.93, bottom=0.07, wspace=0.42)
    return save(fig, path)


def chart_intervals(study: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 2.75))
    for i, s in enumerate(reversed(SECTORS)):
        r, random = study["rows"].loc[(s, "static")], study["random"][s]
        lo, mid, hi = np.percentile(random, [2.5, 50, 97.5])
        ax.barh(i, hi - lo, left=lo, height=0.52, color=CHANCE, alpha=0.28, lw=0)
        ax.plot([mid, mid], [i - 0.26, i + 0.26], color=CHANCE, lw=1.4)
        ax.plot([r.sharpe_lo, r.sharpe_hi], [i, i], color=PETROL, lw=1.6, solid_capstyle="butt")
        ax.plot(r.sharpe, i, "o", color=PETROL, ms=6.5)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(range(len(SECTORS)), [label(s) for s in reversed(SECTORS)])
    ax.get_yticklabels()[0].set_fontweight(600)
    ax.axhline(0.5, color=RULE, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Sharpe ratio after costs")
    fig.subplots_adjust(left=0.1, right=0.985, top=0.98, bottom=0.17)
    return save(fig, path)


def chart_years(study: dict, path: Path) -> tuple[Path, pd.DataFrame]:
    daily = study["daily"][[f"{s}_static" for s in SECTORS]]
    years = ((1 + daily).groupby(daily.index.year).prod() - 1).T * 100
    years.index = SECTORS
    fig, ax = plt.subplots(figsize=(7.4, 2.35))
    cmap = LinearSegmentedColormap.from_list("pair", [OCHRE, "#FFFFFF", PETROL])
    limit = np.abs(years.to_numpy()).max()
    ax.imshow(years, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), v in np.ndenumerate(years.to_numpy()):
        ax.text(j, i, num(v, 1), ha="center", va="center", color="white" if abs(v) > limit * 0.62 else INK,
                weight=600 if i == len(years) - 1 else 400)
    ax.set_xticks(range(years.shape[1]), years.columns)
    ax.set_yticks(range(len(years)), [label(s) for s in years.index])
    ax.set_xticks(np.arange(years.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(years) + 1) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", axis="both", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.995, top=0.9, bottom=0.01)
    return save(fig, path), years


def chart_choices(study: dict, path: Path) -> Path:
    fig, (gain, cost) = plt.subplots(1, 2, figsize=(7.4, 2.7), width_ratios=[1.25, 1])
    for i, s in enumerate(reversed(SECTORS)):
        for v, dy in (("ml", 0.16), ("kalman", -0.16)):
            g, color = study["gain"][s][v], VARIANT[v][1]
            gain.plot([g["lo"], g["hi"]], [i + dy] * 2, color=color, lw=1.5, solid_capstyle="butt")
            gain.plot(g["gain"], i + dy, "o", color=color, ms=4.5)
    gain.axvline(0, color=INK, lw=0.6)
    gain.set_yticks(range(len(SECTORS)), [label(s) for s in reversed(SECTORS)])
    gain.set_ylim(-0.5, len(SECTORS) + 0.25)
    gain.grid(axis="y", visible=False)
    gain.grid(axis="x")
    gain.spines["left"].set_visible(False)
    gain.set_title("Change in Sharpe ratio against the fixed hedge")
    gain.text(0.62, 5.8, "ML filter", color=OCHRE, weight=600, ha="right", va="center")
    gain.text(-0.55, 5.8, "Kalman hedge", color=CHANCE, weight=600, va="center")
    table = study["cost"]
    for v in ("kalman", "ml", "static"):
        cost.plot(table.index, table[v], color=VARIANT[v][1], lw=1.4, marker="o", ms=3.5)
    end_labels(cost, [(table[v].iloc[-1], VARIANT[v][0].replace("With ", ""), VARIANT[v][1]) for v in VARIANT],
               table.index[-1], 0.1)
    cost.axhline(0, color=INK, lw=0.6)
    cost.set_xticks(table.index)
    cost.set_xlabel("Trading cost, basis points per side")
    cost.set_title("Sharpe ratio, five sectors together")
    fig.subplots_adjust(left=0.1, right=0.87, top=0.9, bottom=0.17, wspace=0.2)
    return save(fig, path)


def chart_exam(study: dict, path: Path) -> Path:
    fig, (effect, ax) = plt.subplots(1, 2, figsize=(7.4, 2.9), width_ratios=[1, 1.45])
    e = pd.Series(study["chosen"]["effect_on_sharpe"]).rename(CHANGE_NAMES).sort_values()
    effect.barh(e.index, e, color=[PETROL if v > 0 else OCHRE for v in e], height=0.55)
    for i, v in enumerate(e):
        effect.text(max(v, 0) + 0.006, i, num(v), va="center", color=PETROL if v > 0 else OCHRE, weight=600)
    effect.axvline(0, color=INK, lw=0.6)
    effect.set_xlim(e.min() * 1.05, 0.085)
    effect.grid(False)
    effect.set_xticks([])
    effect.spines[["left", "bottom"]].set_visible(False)
    effect.set_title("Average effect on the Sharpe ratio, seen data", x=-0.72)
    v, picked = study["versions"], study["chosen"]["chosen"]
    seen = {"original": v.iloc[0], "chosen": v[(v[list(picked)] == list(picked.values())).all(axis=1)].iloc[0]}
    groups = [("Seen data", seen), *[(name, {k: study["exam"].loc[(key, "all", k)] for k in seen}) for name, key in (
        ("Unseen: 2003 to 2014", "earlier years"), ("Unseen: new sectors", "new sectors"),
        ("All unseen data", "both"))]]
    for i, (_, pair) in enumerate(reversed(groups)):
        for k, dy, color in (("original", 0.15, CHANCE), ("chosen", -0.15, PETROL)):
            r = pair[k]
            ax.plot([r["sharpe_lo"], r["sharpe_hi"]], [i + dy] * 2, color=color, lw=1.6, solid_capstyle="butt")
            ax.plot(r["sharpe"], i + dy, "o", color=color, ms=5)
    ax.axvline(0, color=INK, lw=0.6)
    ax.axhline(2.5, color=RULE, lw=0.8)
    ax.set_yticks(range(len(groups)), [g[0] for g in reversed(groups)])
    ax.set_ylim(-0.5, len(groups) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_title("Sharpe ratio after costs", x=0)
    ax.text(1.0, 1.045, "improved", color=PETROL, weight=600, ha="right", transform=ax.transAxes)
    ax.text(0.74, 1.045, "original", color=CHANCE, weight=600, ha="right", transform=ax.transAxes)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.89, bottom=0.09, wspace=0.62)
    return save(fig, path)


# ------------------------------------------------------------------ page furniture
class Hang(Flowable):
    """A section heading in the left margin, level with the first line of the text beside it."""

    def __init__(self, text: str, style: ParagraphStyle):
        super().__init__()
        self.text = Paragraph(text, style)

    def wrap(self, width, height):
        self.text.wrap(HANG - 0.5 * cm, height)
        return width, 0

    def draw(self):
        c = self.canv
        c.setStrokeColor(HexColor(PETROL))
        c.setLineWidth(1.2)
        c.line(-HANG, 5, TEXT_W, 5)
        self.text.drawOn(c, -HANG, -self.text.height)
        if self.text.text:
            c.bookmarkPage(self.text.text)
            c.addOutlineEntry(self.text.text, self.text.text)


class FullWidth(Flowable):
    """An image or table that spans the margin column too."""

    def __init__(self, content, width: float = FULL_W):
        super().__init__()
        self.content, self.w = content, width

    def wrap(self, width, height):
        if isinstance(self.content, Path):
            iw, ih = ImageReader(str(self.content)).getSize()
            self.h = self.w * ih / iw
        else:
            _, self.h = self.content.wrap(self.w, height)
        return width, self.h

    def draw(self):
        if isinstance(self.content, Path):
            self.canv.drawImage(str(self.content), -HANG, 0, self.w, self.h)
        else:
            self.content.drawOn(self.canv, -HANG, 0)


def build() -> None:
    register_fonts()
    study, tmp = load_study(), Path(tempfile.mkdtemp())
    banks, energy = run_split(BANKS), run_split(ENERGY)
    pair_png, example = chart_pair(banks, DOCS / "example_pair.png")
    wf_png = chart_walk_forward(study, DOCS / "walk_forward.png")
    intervals, choices = chart_intervals(study, tmp / "i.png"), chart_choices(study, tmp / "c.png")
    exam_png, exam, ho = chart_exam(study, tmp / "e.png"), study["exam"], study["holdout"]
    years_png, years = chart_years(study, tmp / "y.png")

    body = ParagraphStyle("body", fontName="Serif-Regular", fontSize=10, leading=14.4, textColor=HexColor(INK),
                          spaceAfter=7)
    lead = ParagraphStyle("lead", parent=body, fontSize=12.5, leading=17.5, spaceAfter=9)
    title = ParagraphStyle("title", parent=body, fontName="Serif-Semibold", fontSize=31, leading=34, spaceAfter=10)
    head = ParagraphStyle("head", parent=body, fontName="Sans-Semibold", fontSize=12.5, leading=14.5,
                          textColor=HexColor(PETROL))
    sub = ParagraphStyle("sub", parent=body, fontName="Sans-Semibold", fontSize=10.5, spaceBefore=5, spaceAfter=2,
                         keepWithNext=1)
    note = ParagraphStyle("note", parent=body, fontName="Sans-Regular", fontSize=8.8, leading=11.6, spaceAfter=12)
    item = ParagraphStyle("item", parent=body, leftIndent=14, bulletFontName="Serif-Regular", bulletFontSize=10,
                          spaceAfter=5)
    cell = ParagraphStyle("cell", parent=body, fontName="Sans-Regular", fontSize=9, leading=11.5, spaceAfter=0)
    code = ParagraphStyle("code", parent=body, fontName="Courier", fontSize=8.8, leading=13, spaceAfter=8)

    def P(text, style=body):
        return Paragraph(text, style)

    def section(name):
        return [Spacer(1, 12), CondPageBreak(4 * cm), Hang(name, head)]

    def bullets(items, numbered=False):
        return [Paragraph(t, item, bulletText=f"{i}." if numbered else "\u2022") for i, t in enumerate(items, 1)]

    def table(rows, widths, strong=()):
        right = ParagraphStyle("r", parent=cell, alignment=2)
        data = [[Paragraph(f"<b>{c}</b>" if i == 0 or i in strong else str(c), cell if j == 0 else right)
                 for j, c in enumerate(row)] for i, row in enumerate(rows)]
        t = Table(data, colWidths=[w * cm for w in widths], hAlign="LEFT")
        rules = [("LINEBELOW", (0, i), (-1, i), 0.4, HexColor(RULE)) for i in range(1, len(rows))]
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, HexColor(INK)), *rules,
                               ("BACKGROUND", (0, 0), (-1, -1), HexColor("#FFFFFF")),
                               *[("BACKGROUND", (0, i), (-1, i), HexColor(MIST)) for i in strong],
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 3),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        return t

    rows, meta, placebo, gain = study["rows"], study["meta"], study["placebo"], study["gain"]
    a, ml, kal = (rows.loc[("all", v)] for v in ("static", "ml", "kalman"))
    market, cost = study["market"]["static"], study["cost"]["static"]
    bank_p = placebo["banks"]["p_value"]
    excludes = rows[(rows.sharpe_lo > 0) | (rows.sharpe_hi < 0)]
    assert list(excludes.index) == [("banks", "ml")], "Rewrite the sentence on intervals that exclude zero."
    assert all(gain[s]["ml"]["gain"] > 0 and gain[s]["ml"]["lo"] < 0 < gain[s]["ml"]["hi"] for s in SECTORS)
    y, x = example.pair.y, example.pair.x

    story = [
        FullWidth(P("Twenty-four years of pairs trading,<br/>and no reliable edge after costs", title)),
        Spacer(1, 12), FullWidth(pair_png),
        P(f"The bet in one picture. {y} (petrol) against the price its partner {x} implies (ochre). When the gap "
          "is unusually wide the strategy bets it will close; dark gaps are open trades. This was the best of the "
          "five bank pairs traded from 2023, so it flatters the average.", note),
        P(f"When two related stocks drift apart, a pairs trader buys the cheap one, shorts the dear one and waits. "
          f"I tested that idea on five US sectors from {meta['start'][:4]} to {meta['end'][:4]}, always choosing "
          f"pairs from past prices only. After costs it returned <b>{pct(a.annual_return)} a year</b>, with a "
          f"Sharpe ratio of <b>{num(a.sharpe)}</b>.", lead),
        P(f"Pairs picked at random did at least as well <b>{placebo['all']['p_value']:.0%} of the time</b>. The "
          "statistical tests that choose the pairs did not clearly beat chance.", lead),
        P(f"I then improved the strategy and tested it once on data I had never used: the same sectors "
          f"from {ho['span']['earlier years'][0][:4]} to 2014, and five new ones. "
          "The improvement did not hold up.", lead),
        Spacer(1, 4),
        P(f"{AUTHOR}, {date.today().day} {date.today():%B %Y}<br/>"
          f"<a href='https://{REPO}' color='{PETROL}'>{REPO}</a>", note),
        PageBreak()]

    story += section("How it works") + [P(
        "The study repeats one cycle. It learns from three years of prices, trades the next six months, then moves "
        f"forward six months and starts again. That gives {meta['periods']} trading periods that never overlap, "
        f"{meta['pair_tests']:,} pair tests and {meta['trades']:,} trades.")]
    story += bullets([
        "<b>Choose.</b> Test every pair in a sector for cointegration: a Johansen trace test at 95%, and an "
        "Engle-Granger test at 5% in both directions. All must pass. The gap must also halve in 2 to 60 days on "
        "average. Rank by p-value and half-life, and keep at most five.",
        "<b>Hedge.</b> Fit log(Y) = \u03b1 + \u03b2 log(X) on the three past years. Each $1 of Y is held against "
        "$\u03b2 of X.",
        "<b>Trade.</b> Measure the gap in standard deviations from its 60-day average. Open beyond 2. Close when it "
        "is back within 0.5 or has crossed zero. Give up beyond 4, or after 40 days. Orders fill one day after "
        "the signal.",
        f"<b>Pay.</b> {meta['cost_bps']:g} basis points per side on each leg, plus {meta['borrow_bps'] / 100:g}% a "
        "year to borrow the shorted stock. Each trade holds a fixed number of shares.",
    ], numbered=True)
    story += [P("Capital is split equally between five slots per sector, and unfilled slots stay in cash. The "
                "trading rules were set before the first 12-year run and never tuned to it. Intervals come from a "
                "block bootstrap: 2,000 resamples of ten-day blocks.")]

    story += section("Did it work?") + [
        P(f"Barely, and not reliably. Five sectors together earned {pct(a.annual_return)} a year with a worst fall "
          f"of {pct(-a.max_drawdown)}. The 95% interval for the Sharpe ratio runs from {num(a.sharpe_lo)} to "
          f"{num(a.sharpe_hi)}, so zero is well inside it."),
        FullWidth(wf_png),
        P("Left: equal money in each sector. Right: the placebo test. In every period, random pairs from the same "
          "sectors were traded with the same rules, costs and number of pairs. Ochre bars are the random sets that "
          "matched or beat the chosen pairs.", note)]
    story += [KeepTogether([
        P("Sector by sector", sub),
        P(f"Banks and semiconductors look best and energy lost money. The bank p-value of {num(bank_p, 3)} is "
          f"tempting, but five sectors were examined. Corrected for that, it is {num(min(1, 5 * bank_p))}."),
        FullWidth(table(
            [["Sector", "Return a year", "Sharpe ratio", "95% interval", "Worst fall", "Turnover a year",
              "Random as good"]]
            + [[label(s), pct(r.annual_return), num(r.sharpe), f"{num(r.sharpe_lo)} to {num(r.sharpe_hi)}",
                pct(r.max_drawdown), f"{r.turnover_per_year:.1f}\u00d7", f"{placebo[s]['p_value']:.0%}"]
               for s in SECTORS for r in [rows.loc[(s, "static")]]],
            [2.7, 2.4, 2.3, 3.0, 2.2, 2.6, 2.2], strong=(6,))),
        Spacer(1, 8)]),
        KeepTogether([FullWidth(intervals),
                      P("Petrol: the chosen pairs and their 95% interval. Grey: the middle 95% of random-pair sets, "
                        "with their median marked. No sector sits clear of the grey.", note)])]
    worst, best = years.loc["all"].idxmin(), years.loc["all"].idxmax()
    story += [KeepTogether([
        P("Year by year", sub),
        P(f"No sector paid steadily. The five together had their best year in {best} "
          f"({pct(years.loc['all', best] / 100)}) and their worst in {worst} "
          f"({pct(years.loc['all', worst] / 100)})."),
        FullWidth(years_png), Spacer(1, 3),
        P(f"Return in each calendar year after costs, %, fixed hedge. {years.columns[-1]} runs to "
          f"{pd.Timestamp(meta['end']).day} December.", note)])]

    story += section("Can it be improved?") + [
        P("I tried two standard upgrades. Each was compared with the plain version on the same days, because two "
          "versions of one strategy rise and fall together."),
        FullWidth(choices),
        P("Left: lines are 95% intervals, and all of them cross zero. Right: how fast the result fades as trading "
          "gets more expensive.", note)]
    story += bullets([
        "<b>Machine-learning filter.</b> A logistic regression, trained on past signals, skips trades it expects "
        f"to fail. It helped in all five sectors and lifted the combined Sharpe ratio to {num(ml.sharpe)}, but the "
        f"gain of {num(gain['all']['ml']['gain'])} has an interval of {num(gain['all']['ml']['lo'])} to "
        f"{num(gain['all']['ml']['hi'])}. Promising, not proven.",
        "<b>Kalman-filter hedge.</b> Updating \u03b2 daily, with a memory of about 250 days, did not help: the "
        f"combined Sharpe ratio was {num(kal.sharpe)}.",
        f"<b>Costs decide it.</b> With free trading the Sharpe ratio is {num(cost[0])}. At 10 basis points a side "
        f"it is {num(cost[10])}.",
        f"<b>It is close to market-neutral.</b> For each 1% move in SPY the portfolio moves {num(market['beta'], 3)}%. "
        f"With that removed, the yearly return is {pct(market['alpha_per_year'])} (t = {num(market['alpha_t'], 1)}).",
        "<b>One result out of 18 excludes zero:</b> banks with the ML filter. At a 95% level, about one in twenty "
        "would do so by luck.",
    ])

    # --- holdout
    new, luck = exam.loc[("both", "all", "chosen")], ho["placebo"]["both"]["all"]
    pick, gained = study["chosen"], ho["gain"]
    assert [k for k, on in pick["chosen"].items() if on] == ["many", "no_stop", "inverse_vol"] and not ho["passed"]
    assert new.sharpe < 0 and gained["lo"] < 0 < gained["hi"]
    story += section("The final exam") + [
        P("Trying many ideas on the same data always turns up something that looks good. So I split the work in two. "
          "First I tried five changes in all 32 combinations on the data above. A change was kept only if it helped "
          "on average across the 16 matched comparisons. Three were kept, and the Sharpe ratio rose from "
          f"{num(pick['original_sharpe'])} to {num(pick['development_sharpe'])}."),
        P("Then I committed that choice and a pass mark to the public repository, and only afterwards ran it, once, "
          "on data no earlier run had touched: the same five sectors before 2015, and healthcare, industrials, "
          "insurers, property trusts and retail since."),
        FullWidth(exam_png),
        P("Left: distance method means choosing pairs whose prices moved closest together. The ML filter "
          "helped the original version but hurt most others, so the rule dropped it. Right: each version with "
          "its 95% interval.", note),
        P(f"<b>It failed.</b> On all unseen data the improved version had a Sharpe ratio of {num(new.sharpe)} "
          f"({num(new.sharpe_lo)} to {num(new.sharpe_hi)}). To pass, the whole interval had to be above zero and "
          f"fewer than 5% of random sets could do as well. In fact {luck['p_value']:.0%} did."),
        P(f"It still scored {num(gained['gain'])} higher than the original, but that gain is within the range of luck "
          f"({num(gained['lo'])} to {num(gained['hi'])}). I stopped there. Adjusting the strategy again and "
          "re-running would have turned the exam into more practice data."),
    ]

    # --- one split
    bt, et = banks["res"].base_tbl, energy["res"].base_tbl
    net, day = banks["net"], banks["net"].idxmax()
    star, count = pd.Series([t for p in banks["res"].pairs for t in (p.y, p.x)]).value_counts().pipe(
        lambda c: (c.index[0], c.iloc[0]))
    move = banks["prices"][star].pct_change().loc[day]

    def split_rows(name, s):
        out = []
        for kind, t, ci in (("fixed hedge", s["res"].base_tbl, s["ci"]), ("ML filter", s["res"].ml_tbl, s["ml_ci"])):
            r = t.loc["PORTFOLIO"]
            out.append([f"{name}, {kind}", pct(r.total_return), num(r.sharpe), f"{num(ci[0])} to {num(ci[1])}",
                        pct(r.max_drawdown), int(r.trades), f"{r.win_rate:.0%}"])
        return out

    story += section("A closer look at 2023 to 2026") + [
        P("A single test shows why one good backtest means little. Here pairs were chosen once, on 2019 to 2022, "
          f"and traded until {net.index[-1].day} {net.index[-1]:%B %Y}. This is what <font face='Courier' size='9'>"
          "main.py</font> runs."),
        FullWidth(table([["Portfolio", "Total return", "Sharpe ratio", "95% interval", "Worst fall", "Trades",
                          "Trades won"]] + split_rows("Banks", banks) + split_rows("Energy", energy),
                        [4.1, 2.4, 2.2, 3.0, 2.2, 1.6, 1.9])),
        Spacer(1, 8)]
    story += bullets([
        f"<b>One day made the bank result.</b> On {day.day} {day:%B %Y} {star} moved {pct(move, 0)} and the "
        f"portfolio gained {pct(net.max())}. Without that day its total return is "
        f"{pct((1 + net.drop(day)).prod() - 1)}.",
        f"<b>Five pairs were really one bet.</b> {star} is in {count} of the five bank pairs.",
        f"<b>Winning often is not winning.</b> Banks won {bt.loc['PORTFOLIO', 'win_rate']:.0%} of trades and made "
        f"{pct(bt.loc['PORTFOLIO', 'total_return'])}, because the losses were larger than the wins.",
        f"<b>Single pairs vary wildly.</b> Energy pairs ranged from "
        f"{pct(et.drop('PORTFOLIO').total_return.min(), 0)} to {pct(et.drop('PORTFOLIO').total_return.max(), 0)}.",
    ])

    story += section("Faults I found in my own work") + [
        P("Much of the early profit came from mistakes. Each one below now has an automatic test.")]
    story += bullets([
        "<b>The order of the stock list changed the answer.</b> Pairs were tested in one direction only, so "
        "reversing the list cut the bank return from 5.1% to 1.1%. Testing both directions, plus Johansen, removed "
        "the effect and most of the profit.",
        "<b>Some exits were missed.</b> The rule waited for the gap to be near zero, but it can jump straight past "
        "zero overnight. Crossing zero now closes the trade.",
        "<b>Rebalancing was free.</b> Returns assumed both legs were reset to their starting ratio every day at no "
        "cost. Trades now hold a fixed number of shares. This lowered the 12-year Sharpe ratio from 0.16 to "
        f"{num(a.sharpe)}.",
        "<b>Early losses were hidden.</b> The worst fall in the single test was measured from the first day's "
        "value, not from the starting capital.",
        "<b>Paper orders could go wrong.</b> A repeat run could send the same orders twice, a very expensive stock "
        "could leave one leg unhedged, and prices up to five days old could drive a signal. All three are blocked.",
    ])

    story += section("What this cannot tell you") + bullets([
        "<b>Survivors only.</b> The lists hold companies that still trade today, which flatters the results. CMA, "
        "CTRA and QRVO are missing because Yahoo no longer serves their history.",
        "<b>Flat costs.</b> Real spreads and borrow fees rise in a crisis, when these trades are busiest. Market "
        "impact and interest on idle cash are left out.",
        "<b>Daily closes.</b> Gaps that open and close within a day are invisible.",
        "<b>One exam, now used.</b> The unseen data has been seen. Any new idea needs new data, such as other "
        "countries or prices from after this report.",
        "<b>Older costs were higher.</b> Five basis points is too little for the early 2000s, so the true 2003 to 2014 "
        "result would be worse.",
        "<b>Later corrections.</b> The accounting was fixed after the first 12-year run had been seen. The trading "
        "rules were not changed.",
    ])
    story += section("Run it yourself") + [
        P("pip install -r requirements-dev.txt<br/>python main.py --universe energy<br/>"
          "python -m statarb.walkforward<br/>python -m statarb.holdout develop<br/>"
          "python -m statarb.holdout test<br/>python docs/build_report.py", code),
        P("Yahoo revises its adjusted prices and the test runs to the latest close, so a new run will differ "
          f"slightly. This report uses prices to {pd.Timestamp(meta['end']).day} "
          f"{pd.Timestamp(meta['end']):%B %Y}. For research and education, not investment advice.")]

    def footer(c, doc):
        c.setFont("Sans-Regular", 8.5)
        c.setFillColor(HexColor(INK))
        if doc.page > 1:
            c.drawString(LEFT, 1.1 * cm, "Pairs trading after costs")
            c.drawRightString(A4[0] - RIGHT, 1.1 * cm, str(doc.page))

    out = DOCS / "Project_Report.pdf"
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=TEXT_X - 6, rightMargin=RIGHT - 6, topMargin=1.7 * cm,
                      bottomMargin=1.9 * cm,
                      title="Twenty-four years of pairs trading, and no reliable edge after costs",
                      author=AUTHOR, lang="en").build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {out}")


if __name__ == "__main__":
    build()
