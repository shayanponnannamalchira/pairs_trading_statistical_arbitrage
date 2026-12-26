"""Can the strategy be improved without fooling ourselves? Two commands, meant to be run once each, in order.

    python -m statarb.holdout develop     # 32 versions on data already studied; writes results/chosen.json
    python -m statarb.holdout test        # the chosen version on data never studied; writes results/holdout.json

The development data is the walk-forward study: five sectors, 2015 to today. Five changes are switched on and off
in every combination. RULE: keep a change only if it raises the combined Sharpe ratio on average over the 16
matched comparisons with and without it. Averaging is steadier than picking the best of 32, which rewards luck.

The holdout data is the same five sectors before 2015, and five other sectors since 2015. PASS MARK, set before
the holdout was run: on both holdout sets together, the 95% interval of the Sharpe ratio is above zero and the
placebo p-value is below 0.05.
"""
import argparse
import json
import os
from dataclasses import dataclass, replace
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from statarb.backtest import PairResult, backtest_pair, sharpe_gain
from statarb.config import HOLDOUT_UNIVERSES, UNIVERSES, Config
from statarb.data import load_raw
from statarb.ml_filter import EntryFilter, fit_entry_filter
from statarb.pairs import Pair, fit_hedge, half_life, select_closest, select_pairs
from statarb.walkforward import LEDGER, START, period_prices, periods, placebo_test, sharpe, stats

NO_STOP = 1e9
MANY = 20


@dataclass(frozen=True)
class Version:
    """The five changes. All off = the strategy in walkforward.py."""
    distance: bool = False      # choose pairs by price distance instead of cointegration tests
    many: bool = False          # hold up to 20 pairs instead of 5
    no_stop: bool = False       # drop the stop-loss, which sells when the gap, and the expected gain, is widest
    inverse_vol: bool = False   # give calmer pairs more money, instead of equal amounts
    ml: bool = False            # use the machine-learning entry filter

    def apply(self, cfg: Config) -> Config:
        return replace(cfg, top_n=MANY if self.many else cfg.top_n, stop_z=NO_STOP if self.no_stop else cfg.stop_z)


CHANGES = list(Version.__dataclass_fields__)
ORIGINAL = Version()


def pair_weights(formation: pd.DataFrame, pairs: list[Pair], inverse_vol: bool) -> np.ndarray:
    """Average weight 1. Inverse volatility uses formation data only and is limited to 0.5-2x the typical pair."""
    if not inverse_vol or not pairs:
        return np.ones(len(pairs))
    r = formation.pct_change().iloc[1:]
    vol = np.array([((r[p.y] - p.beta * r[p.x]) / (1 + p.beta)).std() for p in pairs])
    w = np.clip(np.median(vol) / vol, 0.5, 2.0)
    return w / w.mean()


def combine(results: list[PairResult], weights: np.ndarray, days: pd.DatetimeIndex, slots: int) -> pd.DataFrame:
    total = np.zeros((len(days), len(LEDGER)))
    for r, w in zip(results, weights, strict=True):
        total += w * r.daily[LEDGER].to_numpy()
    return pd.DataFrame(total / slots, index=days, columns=LEDGER)


def trade(prices: pd.DataFrame, pairs: list[Pair], cfg: Config, filt: EntryFilter | None) -> list[PairResult]:
    return [backtest_pair(prices, p, cfg, filt.entry_ok(prices, p, cfg) if filt else None) for p in pairs]


def random_sets(prices: pd.DataFrame, formation: pd.DataFrame, k: int, version: Version, cfg: Config, draws: int,
                seed: int) -> np.ndarray:
    """Placebo: k random same-sector pairs, traded by exactly the same version of the strategy.

    With the ML filter on, the filter is trained once on all the random candidates of the period.
    """
    days = prices.index[len(formation):]
    if k == 0:
        return np.zeros((len(days), draws))
    logp, pool = np.log(formation), []
    for y, x in combinations(prices.columns, 2):
        alpha, beta = (float((logp[y] - logp[x]).mean()), 1.0) if version.distance else fit_hedge(logp[y], logp[x])
        if beta > 0:
            pool.append(Pair(y, x, beta, alpha, np.nan, half_life(logp[y] - beta * logp[x])))
    pool = [replace(p, half_life=min(p.half_life, 1000.0)) for p in pool]     # a trending gap has no half-life
    filt = fit_entry_filter(formation, pool, cfg) if version.ml else None
    nets = np.column_stack([r.daily["net"].to_numpy() for r in trade(prices, pool, cfg, filt)])
    rng, out = np.random.default_rng(seed), np.empty((len(days), draws))
    for d in range(draws):
        pick = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        out[:, d] = nets[:, pick] @ pair_weights(formation, [pool[i] for i in pick], version.inverse_vol) / cfg.top_n
    return out


def run_period(raw: pd.DataFrame, bounds: tuple[int, int, int], cfg: Config, versions: list[Version], draws: int,
               seed: int) -> dict:
    """Ledger of each version for one sector and one trading period, plus the placebo for the last version."""
    prices, n_form = period_prices(raw, bounds), bounds[1] - bounds[0]
    formation, days = prices.iloc[:n_form], prices.index[n_form:]
    cfg = replace(cfg, train_end=str(formation.index[-1].date()), test_start=str(days[0].date()))
    ranked = {}
    if any(not v.distance for v in versions):
        ranked[False] = select_pairs(formation, replace(cfg, top_n=MANY))[0]
    if any(v.distance for v in versions):
        ranked[True] = [replace(p, half_life=min(p.half_life, 1000.0)) for p in select_closest(formation, MANY)]
    ledgers, cache, trades = {}, {}, {}
    for v in versions:
        c = v.apply(cfg)
        pairs = ranked[v.distance][: c.top_n]
        # The trades do not depend on the weights, so versions that differ only in weights share them.
        key = replace(v, inverse_vol=False)
        if key not in cache:
            filt = fit_entry_filter(formation, pairs, c) if v.ml and pairs else None
            cache[key] = trade(prices, pairs, c, filt)
        ledgers[v] = combine(cache[key], pair_weights(formation, pairs, v.inverse_vol), days, c.top_n)
        trades[v] = sum(len(r.trades) for r in cache[key])
    last = versions[-1]
    random = random_sets(prices, formation, len(ranked[last.distance][: last.apply(cfg).top_n]), last,
                         last.apply(cfg), draws, seed) if draws else None
    return {"ledgers": ledgers, "trades": trades, "random": random}


def run_set(raw: dict[str, pd.DataFrame], cfg: Config, versions: list[Version], draws: int, jobs: int) -> dict:
    """All sectors and periods. Returns daily ledgers per (sector, version), with sectors combined as "all"."""
    tasks = [(s, b) for s, px in raw.items() for b in periods(len(px), cfg)]
    done = Parallel(n_jobs=jobs)(delayed(run_period)(raw[s], b, cfg, versions, draws, seed=i)
                                 for i, (s, b) in enumerate(tasks))
    out = {"ledgers": {}, "random": {}, "trades": {v: sum(d["trades"][v] for d in done) for v in versions},
           "periods": max(len(periods(len(px), cfg)) for px in raw.values())}
    for s in raw:
        mine = [d for (name, _), d in zip(tasks, done, strict=True) if name == s]
        for v in versions:
            out["ledgers"][s, v] = pd.concat([d["ledgers"][v] for d in mine])
        if draws:
            out["random"][s] = pd.DataFrame(np.vstack([d["random"] for d in mine]),
                                            index=out["ledgers"][s, versions[0]].index)
    for v in versions:
        out["ledgers"]["all", v] = sum(out["ledgers"][s, v] for s in raw).dropna() / len(raw)
    if draws:
        out["random"]["all"] = sum(out["random"][s] for s in raw).dropna() / len(raw)
    return out


def choose(table: pd.DataFrame) -> tuple[Version, dict]:
    """Apply the RULE at the top of this file to a table with one row per version and a `sharpe` column."""
    effect = {c: float(table.loc[table[c], "sharpe"].mean() - table.loc[~table[c], "sharpe"].mean()) for c in CHANGES}
    return Version(**{c: e > 0 for c, e in effect.items()}), effect


def load(universes: dict, cfg: Config) -> dict[str, pd.DataFrame]:
    return {s: load_raw(replace(cfg, universe=list(t))).loc[cfg.start:cfg.end].dropna(how="all")
            for s, t in universes.items()}


def develop(cfg: Config, jobs: int, out: Path) -> None:
    versions = [Version(*flags) for flags in product([False, True], repeat=len(CHANGES))]
    res = run_set(load(UNIVERSES, cfg), cfg, versions, draws=0, jobs=jobs)
    table = pd.DataFrame([{**{c: getattr(v, c) for c in CHANGES}, **stats(res["ledgers"]["all", v])}
                          for v in versions])
    chosen, effect = choose(table)
    table.round(4).to_csv(out / "versions.csv", index=False, lineterminator="\n")
    row = table[(table[CHANGES] == [getattr(chosen, c) for c in CHANGES]).all(axis=1)].iloc[0]
    (out / "chosen.json").write_text(json.dumps({
        "chosen": {c: getattr(chosen, c) for c in CHANGES}, "effect_on_sharpe": effect,
        "development_sharpe": float(row["sharpe"]), "original_sharpe": float(table.iloc[0]["sharpe"]),
        "best_of_32_sharpe": float(table["sharpe"].max())}, indent=1), encoding="utf-8", newline="\n")
    print(table.round(3).to_string(), "\n", (out / "chosen.json").read_text())


def test(cfg: Config, jobs: int, out: Path, draws: int) -> None:
    chosen = Version(**json.loads((out / "chosen.json").read_text(encoding="utf-8"))["chosen"])
    versions = [ORIGINAL, chosen]
    # Same sectors, earlier: trading stops where the development data starts to trade.
    first_dev_day = periods_start(load({"banks": UNIVERSES["banks"]}, cfg)["banks"], cfg)
    earlier = replace(cfg, start="2000-01-01")
    sets = {"earlier years": {s: px.loc[:first_dev_day].iloc[:-1] for s, px in load(UNIVERSES, earlier).items()},
            "new sectors": load(HOLDOUT_UNIVERSES, cfg)}
    summary, daily, both = {"rows": [], "placebo": {}, "gain": {}, "trades": {}}, {}, {}
    for name, raw in sets.items():
        res = run_set(raw, cfg, versions, draws, jobs)
        summary["trades"][name] = res["trades"][chosen]
        for (s, v), led in res["ledgers"].items():
            kind = "chosen" if v == chosen else "original"
            summary["rows"].append({"set": name, "sector": s, "version": kind, **stats(led)})
            if s == "all":
                daily[f"{name}, {kind}"] = led["net"]
                both[name, kind] = led
        summary["placebo"][name] = {s: placebo_test(float(sharpe(res["ledgers"][s, chosen]["net"])), sharpe(r))
                                    for s, r in res["random"].items()}
        both[name, "random"] = res["random"]["all"]
    # The two sets cover different years, so together they form one long record.
    joined = {k: pd.concat([both[name, k] for name in sets]) for k in ("original", "chosen", "random")}
    for kind in ("original", "chosen"):
        summary["rows"].append({"set": "both", "sector": "all", "version": kind, **stats(joined[kind])})
    random = sharpe(joined["random"])
    summary["placebo"]["both"] = {"all": placebo_test(float(sharpe(joined["chosen"]["net"])), random)}
    summary["gain"] = sharpe_gain(joined["chosen"]["net"], joined["original"]["net"])
    final = summary["rows"][-1]
    summary["passed"] = bool(final["sharpe_lo"] > 0 and summary["placebo"]["both"]["all"]["p_value"] < 0.05)
    summary["span"] = {n: [str(both[n, "chosen"].index[0].date()), str(both[n, "chosen"].index[-1].date())]
                       for n in sets}
    (out / "holdout.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    pd.DataFrame(daily).round(6).to_csv(out / "holdout_returns.csv", index_label="date", lineterminator="\n")
    pd.Series(random, name="both").round(4).to_csv(out / "holdout_placebo.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(summary["rows"]).round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


def periods_start(raw: pd.DataFrame, cfg: Config) -> pd.Timestamp:
    return raw.index[cfg.formation_days]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["develop", "test"])
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    cfg, out = Config(start=START), Path(args.out)
    out.mkdir(exist_ok=True)
    if args.step == "develop":
        develop(cfg, args.jobs, out)
    else:
        test(cfg, args.jobs, out, args.draws)


if __name__ == "__main__":
    main()
