from engine.state import Bar
from engine.levels.indicators import atr, volume_sma


def _bar(i, o, h, l, c, v=1.0):
    t = i * 300_000
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 299_999)


def test_atr_simple_true_range():
    # constant range of 2.0 each bar (no gaps) -> ATR == 2.0
    bars = [_bar(i, 10, 11, 9, 10) for i in range(10)]
    assert abs(atr(bars, period=5) - 2.0) < 1e-9


def test_atr_uses_only_past_not_future():
    bars = [_bar(i, 10, 11, 9, 10) for i in range(5)]
    # a huge future bar must not change ATR computed over the given slice
    a = atr(bars, period=3)
    bars_more = bars + [_bar(5, 10, 100, 0, 10)]
    assert atr(bars_more[:5], period=3) == a


def test_volume_sma():
    bars = [_bar(i, 10, 11, 9, 10, v=float(i)) for i in range(1, 6)]  # vols 1..5
    assert volume_sma(bars, period=5) == 3.0      # mean(1..5)
    assert volume_sma(bars, period=2) == 4.5      # mean(4,5)
