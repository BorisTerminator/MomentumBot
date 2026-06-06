from engine.levels.config import LevelConfig
from engine.levels.types import (
    Swing, SwingKind, Line, Formation, FormationType,
)


def test_levelconfig_defaults():
    c = LevelConfig()
    assert c.swing_n == 3
    assert c.ladder_days == [1, 2, 3, 7, 14, 30]
    assert c.tol_atr_mult == 0.5
    assert c.break_require_volume is True


def test_line_value_at_sloped():
    # line from (t=0, p=10) to (t=10, p=20): slope 1 per unit time
    ln = Line(t0=0, p0=10.0, t1=10, p1=20.0)
    assert ln.value_at(0) == 10.0
    assert ln.value_at(5) == 15.0
    assert ln.value_at(20) == 30.0      # extrapolates


def test_line_value_at_horizontal():
    ln = Line(t0=0, p0=10.0, t1=10, p1=10.0)
    assert ln.value_at(7) == 10.0


def test_swing_and_formation_construct():
    s = Swing(time=100, price=1.0, kind=SwingKind.HIGH, confirmed_at=300)
    assert s.kind is SwingKind.HIGH
    f = Formation(type=FormationType.NONE, support=None, resistance=None,
                  window_days=0, touches_support=0, touches_resistance=0,
                  confidence=0.0, created_at=0, broken=False, broken_at=None,
                  inner_lines=[])
    assert f.type is FormationType.NONE and f.inner_lines == []


from engine.levels.formation import build_formation


def _hi(t, p):
    return Swing(time=t, price=p, kind=SwingKind.HIGH, confirmed_at=t)


def _lo(t, p):
    return Swing(time=t, price=p, kind=SwingKind.LOW, confirmed_at=t)


def test_build_range_formation():
    # flat resistance ~20, flat support ~10, 3 touches each
    highs = [_hi(i * 300_000, 20.0) for i in range(0, 3)]
    lows = [_lo(i * 300_000, 10.0) for i in range(0, 3)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.05, min_touches=3, window_days=1,
                        now=10 * 300_000, price=15.0)
    assert f.type is FormationType.RANGE
    assert f.touches_support == 3 and f.touches_resistance == 3


def test_build_ascending_channel():
    highs = [_hi(i * 300_000, 20.0 + i) for i in range(0, 4)]
    lows = [_lo(i * 300_000, 10.0 + i) for i in range(0, 4)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.001, min_touches=3, window_days=1,
                        now=4 * 300_000, price=16.0)
    assert f.type is FormationType.ASCENDING


def test_none_when_insufficient_touches():
    highs = [_hi(0, 20.0), _hi(300_000, 20.0)]   # only 2 touches
    lows = [_lo(0, 10.0), _lo(300_000, 10.0)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.05, min_touches=3, window_days=1,
                        now=300_000, price=15.0)
    assert f.type is FormationType.NONE


def test_to_overlays_emits_two_polylines():
    highs = [_hi(i * 300_000, 20.0) for i in range(0, 3)]
    lows = [_lo(i * 300_000, 10.0) for i in range(0, 3)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.05, min_touches=3, window_days=1,
                        now=10 * 300_000, price=15.0)
    ov = f.to_overlays(0, 10 * 300_000)
    kinds = [o["kind"] for o in ov]
    assert kinds.count("polyline") == 2
    # endpoints are [time, price] spanning the requested range
    res = next(o for o in ov if o["style"] == "sell_limit")
    assert res["points"][0][0] == 0 and res["points"][1][0] == 10 * 300_000
    assert abs(res["points"][0][1] - 20.0) < 1e-9
