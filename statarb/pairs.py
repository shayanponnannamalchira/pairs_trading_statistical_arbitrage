"""Pair selection. Called ONLY with the training window."""
import warnings
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from statarb.config import Config


@dataclass(frozen=True)
class Pair:
    y: str
    x: str
    beta: float       # hedge ratio: spread = log(y) - beta*log(x) - alpha
    alpha: float
    pvalue: float
    half_life: float


def half_life(spread: pd.Series) -> float:
    """Half-life of mean reversion from an AR(1) fit: ds_t = a + b*s_{t-1}."""
    s = spread.dropna()
    lag, delta = s.shift(1).iloc[1:], s.diff().iloc[1:]
    b = sm.OLS(delta, sm.add_constant(lag)).fit().params.iloc[1]
    phi = 1.0 + b
    if not 0.0 < phi < 1.0:
        return np.inf
    return float(-np.log(2) / np.log(phi))


def fit_hedge(log_y: pd.Series, log_x: pd.Series) -> tuple[float, float]:
    """OLS of log(y) on log(x). Returns (alpha, beta)."""
    y, x = log_y.to_numpy(), log_x.to_numpy()
    dx = x - x.mean()
    beta = float(dx @ y / (dx @ dx))
    return float(y.mean() - beta * x.mean()), beta


def johansen_passes(pair_logp: pd.DataFrame, level: float = 0.95) -> bool:
    """Johansen trace test for at least one cointegrating vector between two log-price series.

    Unlike Engle-Granger, Johansen treats both series symmetrically, so it is an order-free check.
    det_order=0 puts a constant in the cointegrating relation; k_ar_diff=1 uses one lagged difference.
    """
    col = {0.90: 0, 0.95: 1, 0.99: 2}[level]
    with warnings.catch_warnings():
        # statsmodels casts a tiny imaginary part from its eigen-solver to real; the trace statistic is unaffected
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        res = coint_johansen(pair_logp.dropna().to_numpy(), det_order=0, k_ar_diff=1)
    return bool(res.lr1[0] > res.cvt[0, col])   # H0: rank 0 (no cointegration) rejected


def select_closest(train_prices: pd.DataFrame, n: int) -> list[Pair]:
    """The distance method of Gatev, Goetzmann and Rouwenhorst (2006), the usual academic benchmark.

    Rebase every price to 1 at the start of the window and take the n pairs whose lines stay closest together.
    The hedge is $1 against $1.
    """
    rebased, logp = (train_prices / train_prices.iloc[0]).to_numpy(), np.log(train_prices)
    distance = {(a, b): float(((rebased[:, i] - rebased[:, j]) ** 2).sum())
                for (i, a), (j, b) in combinations(enumerate(train_prices.columns), 2)}
    out = []
    for a, b in sorted(distance, key=distance.get)[:n]:
        y, x = sorted((a, b))
        gap = logp[y] - logp[x]
        out.append(Pair(y, x, 1.0, float(gap.mean()), np.nan, half_life(gap)))
    return out


def select_pairs(train_prices: pd.DataFrame, cfg: Config) -> tuple[list[Pair], dict]:
    logp = np.log(train_prices)
    candidates, n_tests, n_coint = [], 0, 0
    for a, b in combinations(logp.columns, 2):
        n_tests += 1
        # Engle-Granger depends on which series is the dependent one. Test both directions so the
        # result does not depend on the order of the stock list. Both must pass (conservative), and
        # the direction with the stronger result sets the hedge ratio.
        # Johansen is far cheaper than Engle-Granger, so it goes first. All tests must pass, so the
        # order changes only the speed, not which pairs are kept.
        if cfg.require_johansen and not johansen_passes(logp[[a, b]]):
            continue
        p_ab = coint(logp[a], logp[b], trend="c")[1]
        if p_ab >= cfg.pvalue_max:
            continue
        p_ba = coint(logp[b], logp[a], trend="c")[1]
        if p_ba >= cfg.pvalue_max:
            continue
        n_coint += 1
        y, x = (a, b) if p_ab <= p_ba else (b, a)
        pvalue = max(p_ab, p_ba)
        alpha, beta = fit_hedge(logp[y], logp[x])
        if beta <= 0:   # require a genuine long/short pair
            continue
        hl = half_life(logp[y] - beta * logp[x] - alpha)
        if not cfg.min_half_life <= hl <= cfg.max_half_life:
            continue
        candidates.append(Pair(y, x, float(beta), float(alpha), float(pvalue), hl))

    # 5% of tests is an upper bound on chance passes: requiring both directions and Johansen is stricter.
    info = {"n_tests": n_tests, "n_coint": n_coint, "n_after_filters": len(candidates),
            "expected_false_positives_upper_bound": round(cfg.pvalue_max * n_tests, 1)}
    if not candidates:
        return [], info
    df = pd.DataFrame([asdict(p) for p in candidates])
    df["rank"] = df["pvalue"].rank() + df["half_life"].rank()   # low p and short half-life
    df = df.sort_values(["rank", "pvalue"]).head(cfg.top_n).drop(columns="rank")
    return [Pair(**row) for row in df.to_dict("records")], info
