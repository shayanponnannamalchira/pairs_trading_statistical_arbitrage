"""Download, cache and clean adjusted close prices."""
import hashlib
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from statarb.config import Config


def _fetch_close(tickers: list, cfg: Config) -> pd.DataFrame:
    return yf.download(tickers, start=cfg.start, end=cfg.end, auto_adjust=True, progress=False)["Close"]


def _download(cfg: Config) -> pd.DataFrame:
    # Keep a column for every requested ticker, so the cache records which ones had no data.
    prices = _fetch_close(cfg.universe, cfg).reindex(columns=cfg.universe)
    # Yahoo intermittently drops tickers from a batch when rate-limiting, so ask again one by one.
    for ticker in prices.columns[prices.isna().all()]:
        single = _fetch_close([ticker], cfg)
        if ticker in single and single[ticker].notna().any():
            prices[ticker] = single[ticker]
    # Before the close, today's bar is a live quote rather than a closing price.
    now = pd.Timestamp.now(tz="America/New_York")
    if now.hour < 17:
        prices = prices[prices.index < now.tz_localize(None).normalize()]
    return prices


def cache_path(cfg: Config) -> Path:
    """One file per universe, so switching universes does not discard the other's prices."""
    key = hashlib.md5(",".join(sorted(cfg.universe)).encode()).hexdigest()[:8]
    return Path(cfg.data_dir) / f"prices_{key}.csv"


def _cache_is_usable(cached: pd.DataFrame, cfg: Config, age_hours: float) -> bool:
    if cfg.end:
        fresh = cached.index.max() >= pd.Timestamp(cfg.end) - pd.Timedelta(days=5)
    else:   # signals must come from the last close; the age rule stops repeat downloads on market holidays
        now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
        last_close = pd.offsets.BDay().rollback((now - pd.Timedelta(hours=17)).normalize())
        fresh = cached.index.max() >= last_close or age_hours < 12
    covers_start = cached.index.min() <= pd.Timestamp(cfg.start) + pd.Timedelta(days=7)
    covers_universe = set(cfg.universe) <= set(cached.columns)
    return fresh and covers_start and covers_universe


def clean_prices(prices: pd.DataFrame, cfg: Config, max_missing: float = 0.05) -> pd.DataFrame:
    prices = prices.sort_index().loc[cfg.start:cfg.end]
    prices = prices[[c for c in cfg.universe if c in prices.columns]]
    empty = prices.columns[prices.isna().all()]
    if len(empty):
        print(f"No data from Yahoo (delisted or renamed?): {list(empty)}")
        prices = prices.drop(columns=empty)
    sparse = prices.columns[prices.isna().mean() > max_missing]
    if len(sparse):
        print(f"Dropping tickers with >{max_missing:.0%} missing data: {list(sparse)}")
        prices = prices.drop(columns=sparse)
    prices = prices.ffill(limit=3).dropna()  # fill short gaps, drop rows still incomplete
    return prices[(prices > 0).all(axis=1)]


def load_raw(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    """Prices as downloaded, gaps included. Uses the cache when it is recent enough."""
    cache = cache_path(cfg)
    prices = None
    if cache.exists() and not refresh:
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        if _cache_is_usable(cached, cfg, (time.time() - cache.stat().st_mtime) / 3600):
            prices = cached
    if prices is None:
        print("Downloading prices from yfinance...")
        prices = _download(cfg).reindex(columns=cfg.universe)
        if prices.notna().any().sum() < 2:
            raise RuntimeError(
                "yfinance returned no usable price data (check your internet connection / "
                "Yahoo availability, then re-run). Nothing was cached.")
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache)
    return prices


def load_prices(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    return clean_prices(load_raw(cfg, refresh), cfg)
