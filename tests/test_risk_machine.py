import numpy as np

from examples.risk_machine import (
    apply_caps, backtest_portfolio, circuit_breaker, donchian_signal, metrics,
    vol_target_scalar,
)
from examples import trend_basket
from examples.trend_basket import FEE, SLIP


def test_donchian_signal_breakout_and_causal():
    c = np.concatenate([np.full(60, 100.0), np.linspace(101, 130, 60)])
    h = c + 0.5
    l = c - 0.5
    d = donchian_signal(h, l, c, entry_n=20, exit_n=10, allow_short=False)
    assert d.shape == c.shape
    assert set(np.unique(d)).issubset({-1.0, 0.0, 1.0})
    assert d[-1] == 1.0                      # в восходящем пробое держим лонг
    assert d[:21].sum() == 0.0               # на прогреве позиции нет

    # no-lookahead: будущие бары не меняют прошлое направление
    d_short = donchian_signal(h[:90], l[:90], c[:90], 20, 10, False)
    assert np.array_equal(d[:90], d_short)


def test_circuit_breaker_shape():
    assert circuit_breaker(0.0) == 1.0
    assert circuit_breaker(0.06) == 1.0
    assert circuit_breaker(0.10) == 0.0
    assert circuit_breaker(0.15) == 0.0
    assert abs(circuit_breaker(0.08) - 0.5) < 1e-9      # середина
    xs = np.linspace(0, 0.12, 50)
    ys = np.array([circuit_breaker(x) for x in xs])
    assert np.all(np.diff(ys) <= 1e-12)                 # монотонно не возрастает


def test_vol_target_scalar():
    assert vol_target_scalar(0.0, 0.15) == 3.0           # нет волы -> кламп сверху
    assert abs(vol_target_scalar(0.15, 0.15) - 1.0) < 1e-9
    assert abs(vol_target_scalar(0.30, 0.15) - 0.5) < 1e-9
    assert vol_target_scalar(0.001, 0.15) == 3.0         # огромный множитель -> кламп
    assert vol_target_scalar(0.15, 0.15, clamp=0.5) == 0.5


def test_apply_caps_per_symbol_and_gross():
    # кап на символ = доля гросса-ориентира (желаемой книги ДО капа): 900 -> 0.2*1000=200
    raw = np.array([900.0, 50.0, 50.0])
    ref_gross = np.abs(raw).sum()
    capped = apply_caps(raw, equity=1000.0, per_symbol_frac=0.20, gross_frac=10.0)
    assert np.abs(capped).max() <= 0.20 * ref_gross + 1e-6      # доминант срезан
    assert np.abs(capped).max() < np.abs(raw).max()            # реально срезали

    capped2 = apply_caps(np.array([1000.0, -1000.0, 1000.0]), equity=1000.0,
                         per_symbol_frac=1.0, gross_frac=1.5)
    assert np.abs(capped2).sum() <= 1.5 * 1000.0 + 1e-6

    x = np.array([100.0, -100.0])
    assert np.allclose(apply_caps(x, 1000.0, 1.0, 1.5), x)


def test_metrics_maxdd_and_calmar():
    eq = np.array([100.0, 110.0, 99.0, 120.0])           # пик 110 -> 99 = просадка -10%
    rets = np.diff(eq) / eq[:-1]
    m = metrics(eq, rets, periods_per_year=4)
    assert abs(m["maxdd"] - (-0.10)) < 1e-9
    assert m["total"] > 0
    assert m["calmar"] > 0
    eq2 = np.array([100.0, 101.0, 102.0])
    m2 = metrics(eq2, np.diff(eq2) / eq2[:-1], periods_per_year=4)
    assert m2["maxdd"] >= -1e-12 and m2["calmar"] == 0.0


def _toy_series(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 0.3, n))
    c = np.abs(c) + 1.0
    h = c + rng.uniform(0.1, 0.5, n)
    l = c - rng.uniform(0.1, 0.5, n)
    return h, l, c


def test_risk_off_matches_raw_trend_single_symbol():
    h, l, c = _toy_series()
    entry_n, exit_n = 100, 50
    eq_raw, _, _ = trend_basket.backtest(h, l, c, entry_n, exit_n, allow_short=False,
                                         risk_frac=0.01, fee=FEE, slip=SLIP, atr_period=48)
    res = backtest_portfolio([(h, l, c)], entry_n, exit_n, allow_short=False, risk_on=False)
    assert abs(res["equity"][-1] - eq_raw[-1]) < 1e-6 * eq_raw[-1]


def test_risk_on_reduces_drawdown():
    h, l, c = _toy_series(seed=3)
    off = backtest_portfolio([(h, l, c)], 100, 50, False, risk_on=False)
    on = backtest_portfolio([(h, l, c)], 100, 50, False, risk_on=True)
    m_off = metrics(off["equity"], off["rets"])
    m_on = metrics(on["equity"], on["rets"])
    assert m_on["maxdd"] >= m_off["maxdd"] - 1e-6        # просадка не глубже (ближе к 0)
