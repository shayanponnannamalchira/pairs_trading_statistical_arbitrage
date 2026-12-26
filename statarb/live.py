"""Optional paper trading via Alpaca. DRY-RUN unless execute=True. Keys come from env vars only."""
import os

import pandas as pd

from statarb.config import Config
from statarb.pairs import Pair


def target_shares(signals: pd.DataFrame, pairs: list[Pair], prices: pd.DataFrame, cfg: Config) -> dict:
    per_pair = cfg.live_capital_usd / len(pairs)
    targets: dict = {}
    for p in pairs:
        row = signals[signals["pair"] == f"{p.y}/{p.x}"].iloc[0]
        direction = {"BUY": 1, "SELL": -1, "HOLD": 0}[row["signal"]]
        y_usd = per_pair / (1 + abs(p.beta))
        x_usd = abs(p.beta) * y_usd
        y_sh = int(y_usd // prices[p.y].iloc[-1])
        x_sh = int(x_usd // prices[p.x].iloc[-1])
        if not (y_sh and x_sh):     # one leg rounds to zero shares: the other would be an unhedged bet
            y_sh = x_sh = 0
        targets[p.y] = targets.get(p.y, 0) + direction * y_sh   # pairs can share a ticker: net them
        targets[p.x] = targets.get(p.x, 0) - direction * x_sh
    return targets


def orders_to_place(targets: dict, current: dict, universe: list) -> dict:
    """Signed share change per symbol. Holdings outside the strategy universe are never touched.

    Going from long to short (or back) first closes to zero, because a broker rejects one order that crosses
    zero. The next run opens the other side.
    """
    symbols = sorted(set(targets) | (set(current) & set(universe)))
    deltas = {}
    for s in symbols:
        want, have = targets.get(s, 0), current.get(s, 0)
        deltas[s] = -have if want * have < 0 else want - have
    return {s: d for s, d in deltas.items() if d != 0}


def print_orders(prices, signals, pairs, cfg: Config, execute: bool = False) -> None:
    targets = target_shares(signals, pairs, prices, cfg)
    key, secret = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    client, current, pending = None, {}, []
    if key and secret:
        try:
            from alpaca.trading.client import TradingClient
            client = TradingClient(key, secret, paper=True)
            current = {pos.symbol: int(float(pos.qty)) for pos in client.get_all_positions()}
            pending = sorted({o.symbol for o in client.get_orders()} & set(cfg.universe))   # open orders
        except ImportError:
            print("alpaca-py not installed: assuming a flat account, dry-run only.")
    else:
        print("ALPACA_API_KEY / ALPACA_SECRET_KEY not set: assuming a flat account, dry-run only.")

    if execute and not client:
        print("Cannot execute without an account.")
    if execute and pending:     # sending again before these fill would double the position
        print(f"Orders still open for {', '.join(pending)}: nothing sent. Wait for them to fill, then re-run.")
        execute = False

    print(f"\n{'EXECUTING on paper account' if execute and client else 'DRY RUN - no orders sent'}")
    orders = orders_to_place(targets, current, cfg.universe)
    if not orders:
        print("  nothing to do: holdings already match the signals")
    for sym, delta in orders.items():
        side = "BUY" if delta > 0 else "SELL"
        print(f"  {side:4s} {abs(delta):5d} {sym}  (target {targets.get(sym, 0):+d}, current {current.get(sym, 0):+d})")
        if execute and client:
            from alpaca.trading.enums import OrderSide, TimeInForce
            from alpaca.trading.requests import MarketOrderRequest
            client.submit_order(MarketOrderRequest(
                symbol=sym, qty=abs(delta),
                side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                time_in_force=TimeInForce.DAY))
