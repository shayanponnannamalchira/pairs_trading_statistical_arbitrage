"""The full research pipeline as one function, shared by the CLI (main.py) and the dashboard (app.py)."""
from dataclasses import dataclass

import pandas as pd

from statarb.backtest import PairResult, backtest_pair, summarize
from statarb.config import Config
from statarb.ml_filter import EntryFilter, fit_entry_filter
from statarb.pairs import Pair, select_pairs
from statarb.strategy import latest_signals


@dataclass
class PipelineResult:
    train: pd.DataFrame
    test: pd.DataFrame
    pairs: list[Pair]
    info: dict                          # how many pairs were tested / passed
    base: list[PairResult]
    base_tbl: pd.DataFrame | None
    ml: list[PairResult] | None         # None = filter skipped or not trainable
    ml_tbl: pd.DataFrame | None
    ml_filter: EntryFilter | None
    signals: pd.DataFrame


def split(prices: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = prices.loc[:cfg.train_end], prices.loc[cfg.test_start:]
    if len(train) < 2 * cfg.z_window or len(test) < 2:
        raise ValueError(f"Not enough price history: {len(train)} training days, {len(test)} test days.")
    if train.index.max() >= test.index.min():
        raise ValueError("Training and test windows overlap.")
    return train, test


def run_pipeline(prices: pd.DataFrame, cfg: Config, use_ml: bool = True,
                 selection: tuple[list[Pair], dict] | None = None) -> PipelineResult:
    """`selection` lets a caller reuse a cached select_pairs() result; it is the slow step."""
    train, test = split(prices, cfg)
    pairs, info = selection or select_pairs(train, cfg)      # sees TRAIN ONLY
    if not pairs:
        return PipelineResult(train, test, [], info, [], None, None, None, None, pd.DataFrame())

    base = [backtest_pair(prices, p, cfg) for p in pairs]
    filt = fit_entry_filter(train, pairs, cfg) if use_ml else None
    ml = [backtest_pair(prices, p, cfg, filt.entry_ok(prices, p, cfg)) for p in pairs] if filt else None
    return PipelineResult(train, test, pairs, info, base, summarize(base), ml,
                          summarize(ml) if ml else None, filt, latest_signals(prices, pairs, cfg))
