"""Детектор свежей проторговки: укладывается ли последнее окно в узкий ATR-коридор.

Причинно: читает только переданные (прошлые) бары.
"""
from engine.levels.indicators import atr


def is_consolidating(bars, cfg):
    """True, если последние `consol_bars` баров умещаются в коридор
    `max(high) - min(low) <= consol_atr_mult * ATR`. Только прошлое."""
    window = bars[-cfg.consol_bars:]
    if len(window) < cfg.consol_bars:
        return False
    a = atr(bars, cfg.atr_period)
    if a <= 0:
        return False
    rng = max(b.high for b in window) - min(b.low for b in window)
    return rng <= cfg.consol_atr_mult * a
