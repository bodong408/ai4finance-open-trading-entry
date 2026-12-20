#!/usr/bin/env python3
"""AI4Finance Open Trading Challenge — Automated Alpaca Paper Runner.

STRICT PAPER-ONLY:
- Locked strictly to `paper-api.alpaca.markets` (`paper=True`).
- Never accepts live URLs or credentials.
- Logs verifiable daily equity curve (`logs/equity_curve.csv`) and every trade
  (`logs/trade_log.csv`) for the mandatory 30+ trading-day live paper evaluation.
- Zero manual intervention. Fixed random seed. Zero GOOG/GOOGL exposure.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yfinance as yf

from strategy import UNIVERSE, generate_weights_grok_vol_regime, generate_weights_multi_engine, to_finrl_weights_df

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
EQUITY_CSV = LOGS_DIR / "equity_curve.csv"
TRADES_CSV = LOGS_DIR / "trade_log.csv"
DEFAULT_ENV = Path("/home/ubuntu/.config/ai-trading-lab/paper.env")
DEADBAND_PCT = 3.0
DAILY_LOSS_LIMIT_PCT = 2.0


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        if "=" in s:
            k, v = s.split("=", 1)
            k = k.strip()
            if k and k not in os.environ:
                os.environ[k] = v.strip().strip('"').strip("'")


def fetch_prices(symbols: tuple[str, ...]) -> Dict[str, pd.DataFrame]:
    start = (dt.date.today() - dt.timedelta(days=520)).isoformat()
    end = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        raw = yf.download(sym, start=start, end=end, interval="1d", auto_adjust=True, progress=False, actions=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        df = raw.rename(columns={c: str(c).strip().lower() for c in raw.columns})
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        out[sym] = df
    return out


def diff_orders(targets: Dict[str, float], positions: Dict[str, float], equity: float, deadband_pct: float = DEADBAND_PCT):
    sells, buys = [], []
    for sym in sorted(set(targets) | set(positions)):
        tgt_usd = equity * targets.get(sym, 0.0)
        cur_usd = positions.get(sym, 0.0)
        delta = tgt_usd - cur_usd
        if 100.0 * abs(delta) / max(equity, 1e-6) < deadband_pct:
            continue
        if delta < 0:
            sells.append((sym, "sell", round(abs(delta), 2)))
        else:
            buys.append((sym, "buy", round(delta, 2)))
    return sells + buys


def append_equity(equity: float, gross: float, market_open: bool, weights: Dict[str, float]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    exists = EQUITY_CSV.exists()
    with EQUITY_CSV.open("a", newline="") as fh:
        w = csv.writer(fh)
        if not exists:
            w.writerow(["ts_utc", "equity_usd", "gross_usd", "market_open", "weights_json"])
        w.writerow([
            dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
            f"{equity:.2f}", f"{gross:.2f}", int(market_open), str(weights),
        ])


def append_trade(symbol: str, side: str, notional_usd: float, status: str, order_id: str) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    exists = TRADES_CSV.exists()
    with TRADES_CSV.open("a", newline="") as fh:
        w = csv.writer(fh)
        if not exists:
            w.writerow(["ts_utc", "symbol", "side", "notional_usd", "status", "order_id"])
        w.writerow([
            dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
            symbol, side, f"{notional_usd:.2f}", status, order_id,
        ])


def main() -> None:
    p = argparse.ArgumentParser(description="AI4Finance Open Trading Challenge — Alpaca Paper Runner")
    p.add_argument("--mode", choices=["multi_engine", "grok_vol"], default="multi_engine")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()

    load_env(DEFAULT_ENV)
    base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    if "paper-api.alpaca.markets" not in base_url:
        raise RuntimeError(f"Refusing non-paper Alpaca URL: {base_url}")

    api_key = os.getenv("ALPACA_PAPER_API_KEY", "") or os.getenv("APCA_API_KEY_ID", "")
    secret_key = os.getenv("ALPACA_PAPER_SECRET_KEY", "") or os.getenv("APCA_API_SECRET_KEY", "")
    if not api_key or not secret_key:
        raise RuntimeError("Missing Alpaca paper API keys in ~/.config/ai-trading-lab/paper.env")

    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    client = TradingClient(api_key, secret_key, paper=True)
    acct = client.get_account()
    equity = float(acct.equity)
    last_eq = float(acct.last_equity) or equity
    day_pnl_pct = 100.0 * (equity - last_eq) / last_eq if last_eq > 0 else 0.0
    gross = float(acct.long_market_value) + abs(float(acct.short_market_value))
    positions = {str(pos.symbol): float(pos.market_value) for pos in client.get_all_positions()}
    mkt_open = bool(client.get_clock().is_open)

    prices = fetch_prices(UNIVERSE)
    targets = generate_weights_multi_engine(prices) if args.mode == "multi_engine" else generate_weights_grok_vol_regime(prices)
    wdf = to_finrl_weights_df(targets)
    planned = diff_orders(targets, positions, equity)

    print(
        f"[AI4FINANCE-PAPER] mode={args.mode} | Eq=${equity:,.2f} | Gross=${gross:,.2f} | "
        f"DayPnL={day_pnl_pct:+.2f}% | Open={mkt_open} | Planned={len(planned)}"
    )
    print(wdf.to_string(index=False))

    append_equity(equity, gross, mkt_open, targets)

    if day_pnl_pct <= -DAILY_LOSS_LIMIT_PCT:
        print(f"[KILL-SWITCH] Daily loss {day_pnl_pct:.2f}% <= -{DAILY_LOSS_LIMIT_PCT:.2f}%. Skipping orders.")
        return

    if not args.execute:
        for sym, side, notional in planned:
            print(f"  DRY-RUN: {side.upper()} {sym} ${notional:,.2f}")
        return

    if not mkt_open:
        print("  SKIPPED: Market closed; deferred to next open.")
        return

    for sym, side, notional in planned:
        req = MarketOrderRequest(
            symbol=sym,
            notional=notional,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        res = client.submit_order(order_data=req)
        append_trade(sym, side, notional, str(res.status), str(res.id))
        print(f"  SENT: {side.upper()} {sym} ${notional:,.2f} -> {res.status} ({res.id})")


if __name__ == "__main__":
    main()
