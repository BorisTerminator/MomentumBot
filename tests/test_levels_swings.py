from engine.state import Bar
from engine.levels.config import LevelConfig
from engine.levels.types import SwingKind
from engine.levels.swings import find_swings


def _bar(i, hi, lo):
    t = i * 300_000
    mid = (hi + lo) / 2
    return Bar(open_time=t, open=mid, high=hi, low=lo, close=mid, volume=1.0,
               close_time=t + 299_999)


def test_detects_swing_high_with_lag():
    # peak at index 3; N=2 means it is confirmed at index 5
    highs = [10, 11, 12, 15, 12, 11, 10, 9]
    bars = [_bar(i, h, h - 2) for i, h in enumerate(highs)]
    cfg = LevelConfig(swing_n=2, swing_atr_mult=0.0)
    sw = find_swings(bars, cfg)
    highs_found = [s for s in sw if s.kind == SwingKind.HIGH]
    assert any(s.time == 3 * 300_000 and s.price == 15 for s in highs_found)
    peak = next(s for s in highs_found if s.price == 15)
    assert peak.confirmed_at == 5 * 300_000 + 299_999   # close_time of bar 5


def test_no_swing_without_n_right_bars():
    # peak at the very end cannot be confirmed (no N bars to the right)
    highs = [10, 11, 12, 15]
    bars = [_bar(i, h, h - 2) for i, h in enumerate(highs)]
    cfg = LevelConfig(swing_n=2, swing_atr_mult=0.0)
    sw = find_swings(bars, cfg)
    assert all(s.price != 15 for s in sw)


def test_atr_prominence_filters_noise():
    # tiny 0.1 wiggles should be filtered when swing_atr_mult is high
    highs = [10.0, 10.1, 10.0, 10.1, 10.0, 10.1, 10.0]
    bars = [_bar(i, h, h - 2) for i, h in enumerate(highs)]
    cfg = LevelConfig(swing_n=1, swing_atr_mult=1.0, atr_period=5)
    sw = find_swings(bars, cfg)
    assert sw == []        # nothing prominent enough
