"""One command runs the whole pipeline: python main.py"""
import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from statarb.backtest import plot_equity, plot_pair, portfolio_returns, sharpe_ci
from statarb.config import UNIVERSES, Config
from statarb.data import load_prices
from statarb.pipeline import PipelineResult, run_pipeline


def pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x * 100:.1f}%"


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["total_return"] = df["total_return"].map(pct)
    out["sharpe"] = df["sharpe"].round(2)
    out["max_drawdown"] = df["max_drawdown"].map(pct)
    out["trades"] = df["trades"].astype(int)
    out["win_rate"] = df["win_rate"].map(pct)
    out["turnover_per_yr"] = df["turnover_per_year"].round(1)
    return out


def verdict(table: pd.DataFrame, results: list, label: str, cfg: Config) -> str:
    p, rows = table.loc["PORTFOLIO"], table.drop("PORTFOLIO")
    lo, hi = sharpe_ci(portfolio_returns(results))
    return (f"{label}: out of sample, after {cfg.cost_bps:g} bps/side and borrow fees, the portfolio returned "
            f"{pct(p['total_return'])}, Sharpe {p['sharpe']:.2f} (95% CI {lo:.2f} to {hi:.2f}), "
            f"max drawdown {pct(p['max_drawdown'])}; "
            f"{int((rows['total_return'] > 0).sum())}/{len(rows)} pairs finished positive."
            + (" That interval includes zero, so this is not evidence of an edge." if lo <= 0 <= hi else ""))


def ml_comparison(r: PipelineResult, use_ml: bool) -> str:
    if not use_ml:
        return "ML filter skipped."
    if r.ml_filter is None:
        return "ML filter: too few training events or a single class; not used."
    f, b, m = r.ml_filter, r.base_tbl.loc["PORTFOLIO"], r.ml_tbl.loc["PORTFOLIO"]
    helped = "raised" if m["sharpe"] > b["sharpe"] else "did NOT raise"
    return (f"ML filter (logistic regression, {f.n_train} overlapping train events, base rate {f.base_rate:.2f}, "
            f"threshold {f.threshold:.2f}). Return {pct(b['total_return'])} -> {pct(m['total_return'])}, "
            f"Sharpe {b['sharpe']:.2f} -> {m['sharpe']:.2f}, trades {int(b['trades'])} -> {int(m['trades'])}. "
            f"The filter {helped} Sharpe on this one window.")


def write_report(r: PipelineResult, window: str, pairs_df: pd.DataFrame, ml_note: str, cfg: Config) -> None:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(exist_ok=True)
    r.base_tbl.to_csv(out_dir / "results_baseline.csv")
    if r.ml_tbl is not None:
        r.ml_tbl.to_csv(out_dir / "results_ml_filter.csv")
    plot_equity(r.base, r.ml, str(out_dir / "equity_curves.png"))
    for res in r.base:
        plot_pair(res, cfg, str(out_dir / f"pair_{res.pair.y}_{res.pair.x}.png"))

    def block(df: pd.DataFrame, index: bool = True) -> str:
        return f"```\n{df.to_string(index=index)}\n```\n"

    lines = [f"# Results\n\n{window}\n\nCosts: {cfg.cost_bps} bps per side per leg, "
             f"{cfg.borrow_bps:g} bps a year to borrow the short leg, "
             f"signals filled {cfg.exec_lag} day(s) after the close. All numbers are net of costs.\n",
             f"## Verdict\n\n{verdict(r.base_tbl, r.base, 'Baseline', cfg)}\n",
             f"## Selected pairs (training window)\n\n{block(pairs_df, index=False)}",
             f"## Baseline, out of sample (all selected pairs)\n\n{block(fmt(r.base_tbl))}"]
    if r.ml_tbl is not None:
        lines.append(f"## With ML filter\n\n{verdict(r.ml_tbl, r.ml, 'ML filter', cfg)}\n\n{block(fmt(r.ml_tbl))}")
    lines += [f"## ML comparison\n\n{ml_note}\n",
              f"## Latest signals (as of last close; execute next session)\n\n{block(r.signals, index=False)}"]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Select pairs, backtest out of sample, print today's signals.")
    ap.add_argument("--universe", choices=list(UNIVERSES), default="banks")
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    ap.add_argument("--no-ml", action="store_true", help="skip the ML filter")
    ap.add_argument("--live", action="store_true", help="print Alpaca orders (dry-run)")
    ap.add_argument("--execute", action="store_true", help="with --live: submit to PAPER account")
    args = ap.parse_args()
    if args.execute and not args.live:
        ap.error("--execute only works together with --live")

    cfg = Config(universe=list(UNIVERSES[args.universe]))
    prices = load_prices(cfg, refresh=args.refresh)
    r = run_pipeline(prices, cfg, use_ml=not args.no_ml)

    window = (f"TRAIN {r.train.index[0].date()} -> {r.train.index[-1].date()} ({len(r.train)} days) | "
              f"TEST {r.test.index[0].date()} -> {r.test.index[-1].date()} ({len(r.test)} days)")
    print(window)
    print(f"Tested {r.info['n_tests']} pairs; {r.info['n_coint']} passed Engle-Granger both ways (p<{cfg.pvalue_max})"
          f"{' and Johansen' if cfg.require_johansen else ''} "
          f"(at most ~{r.info['expected_false_positives_upper_bound']} expected by chance alone); "
          f"{r.info['n_after_filters']} passed beta/half-life filters.")
    if not r.pairs:
        print("No pairs selected. Nothing to backtest.")
        return

    pairs_df = pd.DataFrame([asdict(p) for p in r.pairs]).round(4)
    ml_note = ml_comparison(r, use_ml=not args.no_ml)
    write_report(r, window, pairs_df, ml_note, cfg)

    print("\nSelected pairs (train window):\n", pairs_df.to_string(index=False))
    print("\n" + verdict(r.base_tbl, r.base, "Baseline", cfg))
    print("\nBaseline results (out of sample, net of costs):\n", fmt(r.base_tbl).to_string())
    if r.ml_tbl is not None:
        print("\n" + verdict(r.ml_tbl, r.ml, "ML filter", cfg))
        print("\nWith ML filter:\n", fmt(r.ml_tbl).to_string())
    print("\n" + ml_note)
    print("\nLatest signals:\n", r.signals.to_string(index=False))
    print(f"\nSaved report, CSVs and charts to {cfg.output_dir}/")

    if args.live:
        from statarb.live import print_orders
        print_orders(prices, r.signals, r.pairs, cfg, execute=args.execute)


if __name__ == "__main__":
    main()
