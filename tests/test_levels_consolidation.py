from engine.state import Bar
from engine.levels.config import LevelConfig
from engine.levels.consolidation import is_consolidating


def _bar(i, hi, lo):
    t = i * 300_000
    mid = (hi + lo) / 2
    return Bar(open_time=t, open=mid, high=hi, low=lo, close=mid, volume=1.0,
               close_time=t + 299_999)


def _cfg(**kw):
    return LevelConfig(atr_period=14, consol_bars=12, consol_atr_mult=2.0, **kw)


def test_narrow_corridor_is_consolidating():
    # 30 bars wiggling inside a tight 0.2-wide band -> ATR small, range small.
    bars = [_bar(i, 10.1, 9.9) for i in range(30)]
    assert is_consolidating(bars, _cfg()) is True


def test_strong_trend_is_not_consolidating():
    # steadily rising bars: recent window spans far more than 2*ATR.
    bars = [_bar(i, 10.0 + i, 9.0 + i) for i in range(30)]
    assert is_consolidating(bars, _cfg()) is False


def test_wide_range_is_not_consolidating():
    # quiet history (small ATR) then a recent blow-out window.
    bars = [_bar(i, 10.05, 9.95) for i in range(20)]
    bars += [_bar(20 + i, 10.0 + 5 * (i % 2), 9.0 - 5 * (i % 2))
             for i in range(12)]
    assert is_consolidating(bars, _cfg()) is False


def test_too_few_bars_is_not_consolidating():
    bars = [_bar(i, 10.1, 9.9) for i in range(5)]
    assert is_consolidating(bars, _cfg()) is False


def test_only_past_window_matters():
    # appending a future blow-out bar must not change the verdict for the
    # window that ends before it; is_consolidating only reads what it is given.
    quiet = [_bar(i, 10.1, 9.9) for i in range(30)]
    assert is_consolidating(quiet, _cfg()) is True
    spike = quiet + [_bar(30, 50.0, 1.0)]
    # the spike (now the last bar) widens the recent window -> False
    assert is_consolidating(spike, _cfg()) is False
