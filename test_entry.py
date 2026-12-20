"""Unit tests for AI4Finance Open Trading Challenge entry (zero secrets, CI-ready)."""
import numpy as np
import pandas as pd

from strategy import SAFE, generate_weights_grok_vol_regime, generate_weights_multi_engine, to_finrl_weights_df


def _synth_df(n: int = 320, drift: float = 0.0006, vol: float = 0.01, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = drift + vol * rng.standard_normal(n)
    close = 100.0 * np.exp(np.cumsum(rets))
    return pd.DataFrame({
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": np.full(n, 1_000_000.0),
    })


def test_weights_sum_to_one_and_no_goog():
    prices = {sym: _synth_df(seed=i) for i, sym in enumerate(("SPY", "QQQ", "GLD", "TLT", "DBC", "EWJ", "EWG", "EFA", "EEM", "BIL"))}
    w_me = generate_weights_multi_engine(prices)
    w_gv = generate_weights_grok_vol_regime(prices)
    for w in (w_me, w_gv):
        assert all(v >= 0 for v in w.values())
        assert abs(sum(w.values()) - 1.0) <= 0.02
        assert "GOOG" not in w and "GOOGL" not in w
    df = to_finrl_weights_df(w_me, "2026-12-21")
    assert list(df.columns) == ["date", "ticker", "weight"]
    assert len(df) >= 1


def test_bear_regime_parks_in_bil():
    prices = {sym: _synth_df(drift=-0.003, seed=i) for i, sym in enumerate(("SPY", "QQQ", "GLD", "TLT", "DBC", "BIL"))}
    w_gv = generate_weights_grok_vol_regime(prices)
    assert w_gv == {SAFE: 1.0}
