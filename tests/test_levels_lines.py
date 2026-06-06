from engine.levels.types import Swing, SwingKind, Line
from engine.levels.lines import best_line


def _sw(t, p):
    return Swing(time=t, price=p, kind=SwingKind.LOW, confirmed_at=t)


def test_picks_line_through_most_touches_ignoring_outlier():
    # 4 points on a flat line at price 10, one outlier far below
    pts = [_sw(0, 10.0), _sw(1, 10.0), _sw(2, 10.0), _sw(3, 10.0), _sw(4, 2.0)]
    ln = best_line(pts, tol=0.2)
    assert ln is not None
    assert ln.touches == 4                 # the outlier is not counted
    assert abs(ln.value_at(10) - 10.0) < 1e-9


def test_sloped_line_touch_count():
    # points on y = x exactly (slope 1)
    pts = [_sw(i, float(i)) for i in range(5)]
    ln = best_line(pts, tol=0.1)
    assert ln.touches == 5
    assert abs(ln.value_at(10) - 10.0) < 1e-9


def test_seed_lines_considered_as_candidates():
    # only two points (can't out-vote), but a seed line matches all of them
    pts = [_sw(0, 5.0), _sw(4, 5.0)]
    seed = Line(t0=0, p0=5.0, t1=1, p1=5.0)
    ln = best_line(pts, tol=0.1, seeds=[seed])
    assert ln.touches == 2


def test_returns_none_with_fewer_than_two_points():
    assert best_line([_sw(0, 10.0)], tol=0.2) is None
