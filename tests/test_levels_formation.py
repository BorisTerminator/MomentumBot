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
