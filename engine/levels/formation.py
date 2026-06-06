"""Сборка формации из независимых границ + классификация по двум наклонам."""
from engine.levels.lines import best_line
from engine.levels.types import Formation, FormationType, Line


def _slope_per_bar(line: "Line") -> float:
    if line is None or line.t1 == line.t0:
        return 0.0
    return (line.p1 - line.p0) / (line.t1 - line.t0) * 300_000


def _classify(support, resistance, atr_value, flat_slope_atr):
    if support is None or resistance is None:
        return FormationType.NONE
    unit = atr_value if atr_value > 0 else 1.0
    s = _slope_per_bar(support) / unit
    r = _slope_per_bar(resistance) / unit
    flat = flat_slope_atr
    s_up, s_dn = s > flat, s < -flat
    r_up, r_dn = r > flat, r < -flat
    s_flat = not s_up and not s_dn
    r_flat = not r_up and not r_dn
    if s_flat and r_flat:
        return FormationType.RANGE
    if (s_up or s_flat) and (r_up or r_flat) and (s_up or r_up):
        return FormationType.ASCENDING
    if (s_dn or s_flat) and (r_dn or r_flat) and (s_dn or r_dn):
        return FormationType.DESCENDING
    if r_dn and s_up:
        return FormationType.CONTRACTING
    return FormationType.NONE


def build_formation(highs, lows, atr_value, tol, flat_slope_atr, min_touches,
                    window_days, now, price, seeds_high=(), seeds_low=(),
                    require_containment=True):
    """highs/lows — подтверждённые свинги; возвращает Formation (или NONE-тип)."""
    resistance = best_line(list(highs), tol, seeds=seeds_high)
    support = best_line(list(lows), tol, seeds=seeds_low)

    none = Formation(type=FormationType.NONE, support=None, resistance=None,
                     window_days=window_days, touches_support=0,
                     touches_resistance=0, confidence=0.0, created_at=now,
                     broken=False, broken_at=None, inner_lines=[])
    if support is None or resistance is None:
        return none
    if support.touches < min_touches or resistance.touches < min_touches:
        return none
    # containment: price between the two boundaries at `now`
    if require_containment:
        s_now, r_now = support.value_at(now), resistance.value_at(now)
        lo_b, hi_b = min(s_now, r_now), max(s_now, r_now)
        if not (lo_b <= price <= hi_b):
            return none

    ftype = _classify(support, resistance, atr_value, flat_slope_atr)
    if ftype is FormationType.NONE:
        return none
    conf = float(support.touches + resistance.touches)
    return Formation(type=ftype, support=support, resistance=resistance,
                     window_days=window_days, touches_support=support.touches,
                     touches_resistance=resistance.touches, confidence=conf,
                     created_at=now, broken=False, broken_at=None,
                     inner_lines=[])
