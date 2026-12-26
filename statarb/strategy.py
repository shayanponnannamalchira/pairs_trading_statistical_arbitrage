"""Spread, rolling z-score, and the entry/exit state machine."""
import numpy as np
import pandas as pd

from statarb.config import Config
from statarb.pairs import Pair


def compute_spread(prices: pd.DataFrame, pair: Pair) -> pd.Series:
    """Uses the hedge ratio fitted on the training window. Nothing is refit here."""
    return np.log(prices[pair.y]) - pair.beta * np.log(prices[pair.x]) - pair.alpha


def kalman_hedge(log_y: pd.Series, log_x: pd.Series, train_end: str, pair: Pair,
                 memory_days: float) -> tuple[pd.Series, pd.Series]:
    """Track alpha and beta as random walks with a Kalman filter. Returns (spread, beta).

    spread[t] is the forecast error using the state from t-1. beta[t] includes day t, so it is known at
    that close. The filter starts from the training-window OLS fit. Its noise levels come from the training
    residuals and are set so that it forgets over roughly `memory_days`. That has to be much longer than a
    pair's half-life, or the filter absorbs the very gap we want to trade.
    """
    train_x = log_x.loc[:train_end]
    mean_x, var_x = train_x.mean(), train_x.var()
    r = (log_y - pair.beta * log_x - pair.alpha).loc[:train_end].var()     # observation noise
    scale = np.diag([1.0, 1.0 / var_x])        # x is centred, so alpha and beta are nearly independent
    q, p = r / memory_days**2 * scale, r / memory_days * scale
    state = np.array([pair.alpha + pair.beta * mean_x, pair.beta])
    spread, beta = np.empty(len(log_y)), np.empty(len(log_y))
    for t, (y, x) in enumerate(zip(log_y.to_numpy(), log_x.to_numpy() - mean_x, strict=True)):
        h = np.array([1.0, x])
        p = p + q
        error = y - h @ state
        gain = p @ h / (h @ p @ h + r)
        state = state + gain * error
        p = p - np.outer(gain, h @ p)
        spread[t], beta[t] = error, state[1]
    return pd.Series(spread, index=log_y.index), pd.Series(beta, index=log_y.index)


def hedged_spread(prices: pd.DataFrame, pair: Pair, cfg: Config) -> tuple[pd.Series, pd.Series]:
    """The spread to trade and the hedge ratio known at each close, for cfg.hedge."""
    if cfg.hedge == "static":
        return compute_spread(prices, pair), pd.Series(pair.beta, index=prices.index)
    if cfg.hedge == "kalman":
        return kalman_hedge(np.log(prices[pair.y]), np.log(prices[pair.x]), cfg.train_end, pair,
                            cfg.kalman_memory_days)
    raise ValueError(f"Unknown hedge {cfg.hedge!r}: use 'static' or 'kalman'.")


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    """Trailing window only: z[t] depends on spread[:t+1] and nothing later."""
    return (spread - spread.rolling(window).mean()) / spread.rolling(window).std()


def generate_positions(z: pd.Series, cfg: Config, entry_ok: pd.Series | None = None) -> pd.DataFrame:
    """Target spread position decided at each close: +1 long spread, -1 short, 0 flat.

    Long spread at z < -entry_z, short at z > entry_z. Exit once z has come back to within
    exit_z of zero or crossed it (z can gap right over the band in one day). Stop if z moves
    past stop_z on the entry side, or after max_hold_days. After a stop/timeout, no re-entry
    until z has reverted in the same sense.
    """
    ok = (np.ones(len(z), dtype=bool) if entry_ok is None
          else entry_ok.reindex(z.index).fillna(False).to_numpy(dtype=bool))
    pos, days_held, blocked = 0, 0, 0   # blocked = side of the trade that was stopped out
    targets, events = [], []
    for t, zt in enumerate(z.to_numpy()):
        event = ""
        if np.isnan(zt):
            pass
        elif pos != 0:
            days_held += 1
            stretch = -pos * zt              # how far z still is from zero, on the entry side
            if stretch < cfg.exit_z:
                pos, event = 0, "exit"
            elif stretch > cfg.stop_z:
                pos, blocked, event = 0, pos, "stop"
            elif days_held >= cfg.max_hold_days:
                pos, blocked, event = 0, pos, "timeout"
        elif blocked:
            if -blocked * zt < cfg.exit_z:
                blocked = 0
        elif cfg.entry_z <= abs(zt) < cfg.stop_z and ok[t]:
            pos = -int(np.sign(zt))          # z > 0 -> short spread
            days_held = 0
            event = "enter_long" if pos == 1 else "enter_short"
        targets.append(pos)
        events.append(event)
    out = pd.DataFrame({"target": targets, "event": events}, index=z.index)
    out["signal"] = out["target"].map({1: "BUY", -1: "SELL", 0: "HOLD"})
    return out


def describe_signal(signal: str, pair: Pair) -> str:
    y, x, b = pair.y, pair.x, abs(pair.beta)
    if signal == "BUY":
        return f"Long spread: per $1 of {y} BOUGHT, SHORT ${b:.2f} of {x}"
    if signal == "SELL":
        return f"Short spread: per $1 of {y} SHORTED, BUY ${b:.2f} of {x}"
    return "No position: stay flat (close any open position)"


def latest_signals(prices: pd.DataFrame, pairs: list[Pair], cfg: Config,
                   entry_filters: dict | None = None) -> pd.DataFrame:
    """Signal as of the latest close. Execute at the next session."""
    rows = []
    for p in pairs:
        z = rolling_zscore(compute_spread(prices, p), cfg.z_window)
        ok = None if entry_filters is None else entry_filters.get((p.y, p.x))
        sig = generate_positions(z.loc[cfg.test_start:], cfg, ok)
        last = sig.iloc[-1]
        rows.append({"pair": f"{p.y}/{p.x}", "as_of": sig.index[-1].date(),
                     "z": round(float(z.iloc[-1]), 2), "signal": last["signal"],
                     "event": last["event"], "meaning": describe_signal(last["signal"], p)})
    return pd.DataFrame(rows)
