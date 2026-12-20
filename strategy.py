"""AI4Finance Open Trading Challenge — Weight-Centric Multi-Engine Strategy.

Built for the AI4Finance-Foundation/FinRL-Trading (`FinRL-X`) weight-centric
interface: `w_t = R_t(T_t(A_t(S_t(X_{<=t}))))`.

Compliance & Risk Design:
- Asset universe: US-tradable ETFs ONLY (zero CFDs, zero GOOG/GOOGL).
- Strictly unlevered (sum of weights <= 1.00); idle cash parked in BIL (1-3m T-bills).
- Strictly causal (uses only closed daily bars up to t-1; zero lookahead).
- Fixed random seed for 100% reproducibility.
"""
from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

TREND_ASSETS = ("SPY", "QQQ", "GLD", "TLT", "DBC")
MR_ASSETS = ("SPY", "QQQ", "EWJ", "EWG")
DM_ASSETS = ("SPY", "QQQ", "EFA", "EEM", "GLD", "TLT", "DBC")
SAFE = "BIL"
UNIVERSE = tuple(dict.fromkeys(TREND_ASSETS + MR_ASSETS + DM_ASSETS + (SAFE,)))


@dataclass
class StrategyConfig:
    name: str = "VolScaledMultiEngineETF"
    lookbacks: tuple[int, ...] = (63, 126, 252)
    sma_len: int = 200
    vol_len: int = 60
    max_gross: float = 1.00
    deadband: float = 0.03


def _rsi(closes: np.ndarray, period: int = 2) -> float:
    d = np.diff(closes[-(period * 10 + 1) :])
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    alpha = 1.0 / period
    avg_up, avg_dn = float(up[0]), float(dn[0])
    for i in range(1, len(d)):
        avg_up = alpha * float(up[i]) + (1.0 - alpha) * avg_up
        avg_dn = alpha * float(dn[i]) + (1.0 - alpha) * avg_dn
    if avg_dn <= 1e-12:
        return 100.0
    return float(100.0 - 100.0 / (1.0 + avg_up / avg_dn))


def generate_weights_grok_vol_regime(prices: Dict[str, pd.DataFrame], cfg: StrategyConfig | None = None) -> Dict[str, float]:
    """Vol-Scaled Multi-Horizon Momentum Regime (unlevered, BIL cash parking).

    Based on our Phase 3 blind AI winner (Grok VolScaledMomentumRegime):
    - Assets: SPY, QQQ, TLT, GLD; safe haven BIL.
    - Trend filter: price > both 126d and 252d ago.
    - Macro gate: SPY must pass its own trend filter; otherwise 100% BIL.
    - Inverse 60d realized vol weighting scaled to 12% target portfolio vol, capped at 100%.
    """
    cfg = cfg or StrategyConfig(name="VolScaledMomentumRegime")
    assets = ("SPY", "QQQ", "TLT", "GLD")
    need = 260
    if "SPY" not in prices or len(prices["SPY"]) < need:
        return {SAFE: 1.0}

    spy_c = prices["SPY"]["close"].to_numpy(dtype="float64")
    spy_on = spy_c[-1] > spy_c[-127] and spy_c[-1] > spy_c[-253]
    if not spy_on:
        return {SAFE: 1.0}

    active = []
    vols = {}
    for m in assets:
        df = prices.get(m)
        if df is None or len(df) < need:
            continue
        c = df["close"].to_numpy(dtype="float64")
        if c[-1] > c[-127] and c[-1] > c[-253]:
            rets = np.diff(np.log(c[-cfg.vol_len - 1 :]))
            vol = float(np.std(rets) * np.sqrt(252.0))
            if np.isfinite(vol) and vol > 0.01:
                active.append(m)
                vols[m] = vol

    if not active:
        return {SAFE: 1.0}

    inv_vols = {m: 1.0 / vols[m] for m in active}
    iv_sum = sum(inv_vols.values())
    w = {m: inv_vols[m] / iv_sum for m in active}
    # Vol-target to 12% annualized assuming conservative avg pairwise corr=0.35
    p_vol = float(np.mean([w[m] * vols[m] for m in active]) * np.sqrt(len(active)))
    scale = min(cfg.max_gross, 0.12 / max(p_vol, 0.01))
    targets = {m: round(w[m] * scale, 4) for m in active if w[m] * scale >= 0.01}
    used = sum(targets.values())
    if 1.0 - used >= 0.01:
        targets[SAFE] = round(1.0 - used, 4)
    return targets


def generate_weights_multi_engine(prices: Dict[str, pd.DataFrame], cfg: StrategyConfig | None = None) -> Dict[str, float]:
    """Three-sleeve orthogonal ensemble (50% Vol-Trend, 30% Regime IBS/RSI2, 20% Dual Momentum)."""
    cfg = cfg or StrategyConfig()
    need = 254
    if "SPY" not in prices or len(prices["SPY"]) < need or SAFE not in prices or len(prices[SAFE]) < need:
        return {SAFE: 1.0}

    spy_c = prices["SPY"]["close"].to_numpy(dtype="float64")
    spy_on = float(spy_c[-1]) > float(spy_c[-126]) or float(spy_c[-1]) > float(spy_c[-252])

    # Sleeve A (50%): Vol-Scaled Multi-Horizon Trend
    raw_iv, scores = {}, {}
    for m in TREND_ASSETS:
        df = prices.get(m)
        if df is None or len(df) < need:
            continue
        c = df["close"].to_numpy(dtype="float64")
        vote = sum(1 for lb in cfg.lookbacks if float(c[-1]) > float(c[-1 - lb])) / float(len(cfg.lookbacks))
        if vote <= 0.0:
            continue
        if m in ("SPY", "QQQ") and not spy_on:
            vote *= 0.25
        v60 = float(np.std(np.diff(np.log(c[-61:]))) * np.sqrt(252.0))
        v20 = float(np.std(np.diff(np.log(c[-21:]))) * np.sqrt(252.0))
        if v60 <= 0.01:
            continue
        eff = vote * min(1.0, v60 / max(v20, 0.01))
        raw_iv[m] = eff / v60
        scores[m] = eff
    weights: Dict[str, float] = {}
    if raw_iv:
        iv_sum = sum(raw_iv.values())
        budget = 0.50 * min(1.0, float(np.mean(list(scores.values()))) * 1.15)
        for m, iv in raw_iv.items():
            weights[m] = weights.get(m, 0.0) + min(0.225, budget * (iv / iv_sum))

    # Sleeve B (30%): Regime-Filtered IBS + RSI(2) Pullback Signals (single-bar allocation)
    mr_slot = 0.30 / len(MR_ASSETS)
    for m in MR_ASSETS:
        df = prices.get(m)
        if df is None or len(df) < cfg.sma_len + 2:
            continue
        h = float(df["high"].iloc[-1])
        lo = float(df["low"].iloc[-1])
        cl = float(df["close"].iloc[-1])
        rng = h - lo
        if rng <= 0:
            continue
        c_arr = df["close"].to_numpy(dtype="float64")
        ibs = (cl - lo) / rng
        if cl > float(c_arr[-cfg.sma_len :].mean()) and ibs < 0.20 and _rsi(c_arr, 2) < 20.0:
            weights[m] = weights.get(m, 0.0) + mr_slot

    # Sleeve C (20%): Dual Momentum Top-2 Leader Overlay
    bil_c = prices[SAFE]["close"].to_numpy(dtype="float64")
    bil_comp = float(np.mean([bil_c[-1] / bil_c[-1 - w] - 1.0 for w in (63, 126, 252)]))
    cands = []
    for m in DM_ASSETS:
        df = prices.get(m)
        if df is None or len(df) < need:
            continue
        c = df["close"].to_numpy(dtype="float64")
        if float(c[-1]) <= float(c[-cfg.sma_len :].mean()):
            continue
        mom = float(np.mean([c[-1] / c[-1 - w] - 1.0 for w in (63, 126, 252)])) - bil_comp
        if mom <= 0.0:
            continue
        vol = float(np.std(np.diff(np.log(c[-61:]))) * np.sqrt(252.0))
        if vol > 0.01:
            cands.append((mom, m, vol))
    cands.sort(reverse=True)
    picked = cands[:2]
    if picked:
        budget = 0.20 * (len(picked) / 2.0)
        ivs = [1.0 / v for _, _, v in picked]
        iv_sum = sum(ivs)
        for (_, m, _), iv in zip(picked, ivs):
            weights[m] = weights.get(m, 0.0) + budget * (iv / iv_sum)

    # Normalize safely <= max_gross and park residual in BIL
    total = sum(weights.values())
    if total > cfg.max_gross:
        scale = cfg.max_gross / total
        weights = {m: v * scale for m, v in weights.items()}
        total = cfg.max_gross
    out = {m: round(v, 4) for m, v in sorted(weights.items()) if v >= 0.01}
    rem = max(0.0, 1.0 - sum(out.values()))
    if rem >= 0.01:
        out[SAFE] = round(rem, 4)
    return out


def to_finrl_weights_df(weights: Dict[str, float], as_of_date: Optional[str] = None) -> pd.DataFrame:
    """Format target weights in FinRL-Trading StrategyResult DataFrame schema."""
    d = as_of_date or dt.date.today().isoformat()
    rows = [{"date": d, "ticker": k, "weight": float(v)} for k, v in sorted(weights.items())]
    return pd.DataFrame(rows, columns=["date", "ticker", "weight"])
