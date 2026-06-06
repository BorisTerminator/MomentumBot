"""Причинные индикаторы по 5m-барам: считают только по переданному прошлому."""


def atr(bars, period=14):
    """Average True Range по последним `period` барам (Wilder-упрощённо: среднее TR).

    TR = max(high-low, |high-prev_close|, |low-prev_close|).
    Возвращает 0.0, если баров недостаточно.
    """
    if len(bars) < 2:
        return 0.0
    trs = []
    for i in range(1, len(bars)):
        h, l = bars[i].high, bars[i].low
        pc = bars[i - 1].close
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    window = trs[-period:]
    if not window:
        return 0.0
    return sum(window) / len(window)


def volume_sma(bars, period=20):
    """Простое среднее объёма по последним `period` барам."""
    if not bars:
        return 0.0
    window = bars[-period:]
    return sum(b.volume for b in window) / len(window)
