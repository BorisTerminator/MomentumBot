"""Подтверждённые свинги: фрактал N + фильтр проминентности по ATR."""
from engine.levels.indicators import atr
from engine.levels.types import Swing, SwingKind


def find_swings(bars, cfg):
    """Свинги, подтверждённые к концу `bars` (только прошлое).

    Свинг-хай в баре i: high[i] строго выше high у N баров слева и справа.
    Подтверждается close_time бара i+N. ATR-фильтр: высота над соседними
    минимумами в окне >= swing_atr_mult * ATR.
    """
    n = cfg.swing_n
    out = []
    a = atr(bars, cfg.atr_period)
    min_prom = cfg.swing_atr_mult * a
    for i in range(n, len(bars) - n):
        left = bars[i - n:i]
        right = bars[i + 1:i + 1 + n]
        hi = bars[i].high
        lo = bars[i].low
        neigh = left + right
        if all(hi > b.high for b in neigh):
            # проминентность = насколько high торчит над соседними high
            if hi - max(b.high for b in neigh) >= min_prom:
                out.append(Swing(time=bars[i].open_time, price=hi,
                                 kind=SwingKind.HIGH,
                                 confirmed_at=bars[i + n].close_time,
                                 volume=bars[i].volume))
        if all(lo < b.low for b in neigh):
            # проминентность = насколько low торчит под соседними low
            if min(b.low for b in neigh) - lo >= min_prom:
                out.append(Swing(time=bars[i].open_time, price=lo,
                                 kind=SwingKind.LOW,
                                 confirmed_at=bars[i + n].close_time,
                                 volume=bars[i].volume))
    return out
