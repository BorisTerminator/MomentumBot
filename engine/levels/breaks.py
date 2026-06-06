"""Композитный детектор слома (машина состояний) + разворот роли границы."""
from dataclasses import dataclass

from engine.levels.types import Line, SwingKind


@dataclass
class RetiredLevel:
    line: Line
    kind: SwingKind          # роль ПОСЛЕ разворота (что линия теперь изображает)
    retired_at: int


def flip_role(line: Line, was_kind: SwingKind) -> RetiredLevel:
    new_kind = SwingKind.HIGH if was_kind == SwingKind.LOW else SwingKind.LOW
    return RetiredLevel(line=line, kind=new_kind, retired_at=line.t1)


class BreakState:
    """Отслеживает пробой активной формации по закрытиям 5m.

    pending = (side, bars_seen, any_volume_ok). update() возвращает True ровно
    в тот бар, когда слом подтверждён.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.pending = None
        self._i = 0

    def _beyond(self, bar, resistance, support, tol):
        if resistance is not None and bar.close > resistance.value_at(bar.open_time) + tol:
            return "up"
        if support is not None and bar.close < support.value_at(bar.open_time) - tol:
            return "down"
        return None

    def update(self, bar, resistance, support, tol, vol_sma):
        cfg = self.cfg
        self._i += 1
        side = self._beyond(bar, resistance, support, tol)

        if side is None:
            self.pending = None
            return False

        vol_ok = (not cfg.break_require_volume) or \
            (bar.volume > cfg.break_vol_mult * vol_sma)

        if self.pending is None or self.pending[0] != side:
            self.pending = (side, 1, vol_ok)
        else:
            _, bars_seen, prev_vol = self.pending
            self.pending = (side, bars_seen + 1, prev_vol or vol_ok)

        _, bars_seen, any_vol = self.pending
        persistence_ok = (not cfg.break_require_persistence) or \
            (bars_seen >= cfg.break_confirm_bars)
        volume_ok = (not cfg.break_require_volume) or any_vol

        if persistence_ok and volume_ok:
            self.pending = None
            return True
        return False
