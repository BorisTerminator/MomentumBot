from engine.state import Bar
from engine.levels.config import LevelConfig
from engine.levels.types import Line, Swing, SwingKind
from engine.levels.breaks import BreakState, flip_role


def _bar(i, c, hi=None, lo=None, v=1.0):
    t = i * 300_000
    hi = c + 1 if hi is None else hi
    lo = c - 1 if lo is None else lo
    return Bar(open_time=t, open=c, high=hi, low=lo, close=c, volume=v,
               close_time=t + 299_999)


def _resistance_at(p):
    return Line(t0=0, p0=p, t1=300_000, p1=p)     # flat resistance at p


def test_wick_through_resistance_is_not_a_break():
    res = _resistance_at(20.0)
    bs = BreakState(LevelConfig(break_require_volume=False))
    # close stays at 19 (inside), high pokes to 21
    broken = bs.update(_bar(0, 19.0, hi=21.0), resistance=res, support=None,
                       tol=0.3, vol_sma=1.0)
    assert broken is False


def test_close_beyond_with_persistence_breaks():
    res = _resistance_at(20.0)
    cfg = LevelConfig(break_require_volume=False, break_confirm_bars=3)
    bs = BreakState(cfg)
    # 3 consecutive closes above 20 + tol -> break confirmed on the 3rd
    r1 = bs.update(_bar(0, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    r2 = bs.update(_bar(1, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    r3 = bs.update(_bar(2, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    assert (r1, r2) == (False, False)
    assert r3 is True


def test_return_inside_cancels_pending():
    res = _resistance_at(20.0)
    cfg = LevelConfig(break_require_volume=False, break_confirm_bars=3)
    bs = BreakState(cfg)
    bs.update(_bar(0, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    back = bs.update(_bar(1, 19.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    assert back is False
    assert bs.pending is None         # reset


def test_volume_required_blocks_break_without_volume():
    res = _resistance_at(20.0)
    cfg = LevelConfig(break_require_volume=True, break_require_persistence=False,
                      break_vol_mult=1.5)
    bs = BreakState(cfg)
    # close beyond but volume below 1.5*sma -> no break
    weak = bs.update(_bar(0, 21.0, v=1.0), resistance=res, support=None,
                     tol=0.3, vol_sma=1.0)
    assert weak is False
    strong = bs.update(_bar(1, 21.0, v=2.0), resistance=res, support=None,
                       tol=0.3, vol_sma=1.0)
    assert strong is True


def test_flip_role_makes_support_into_resistance():
    sup = Line(t0=0, p0=10.0, t1=300_000, p1=10.0,
               members=(Swing(0, 10.0, SwingKind.LOW, 0),))
    retired = flip_role(sup, SwingKind.LOW)
    assert retired.kind is SwingKind.HIGH      # support -> resistance
