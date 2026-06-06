"""RANSAC-стиль фит: линия с максимумом касаний свингов в полосе +/-tol."""
from engine.levels.types import Line


def _line_through(a, b):
    return Line(t0=a.time, p0=a.price, t1=b.time, p1=b.price)


def _score(line, points, tol):
    members = tuple(p for p in points if abs(p.price - line.value_at(p.time)) <= tol)
    resid = sum(abs(p.price - line.value_at(p.time)) for p in members)
    return len(members), resid, members


def best_line(points, tol, seeds=()):
    """Перебор пар точек (+ опц. seeds) -> кандидат с максимумом касаний.

    Тай-брейки (детерминизм): больше касаний, затем меньше сумма отклонений,
    затем более поздняя опора t0. Возвращает None, если точек < 2.
    """
    if len(points) < 2:
        return None
    candidates = list(seeds)
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if points[i].time == points[j].time:
                continue
            candidates.append(_line_through(points[i], points[j]))

    best = None
    best_key = None
    for cand in candidates:
        touches, resid, members = _score(cand, points, tol)
        if touches < 2:
            continue
        key = (touches, -resid, cand.t0)
        if best_key is None or key > best_key:
            best_key = key
            best = Line(t0=cand.t0, p0=cand.p0, t1=cand.t1, p1=cand.p1,
                        touches=touches, members=members)
    return best
