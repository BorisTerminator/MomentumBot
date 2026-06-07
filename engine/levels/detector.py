"""Оркестратор уровней (Спек №2.1).

Два независимых источника, склеенные в LevelView:
  * реестр горизонтальных уровней (сила + память) — работает всегда;
  * наклонный канал (Formation) — поверх, после слома ждёт новую проторговку.
"""
from collections import deque

from engine.levels.config import LevelConfig
from engine.levels.indicators import atr, volume_sma
from engine.levels.swings import find_swings
from engine.levels.formation import build_formation
from engine.levels.breaks import BreakState
from engine.levels.consolidation import is_consolidating
from engine.levels.registry import LevelRegistry
from engine.levels.types import Swing, SwingKind, FormationType, LevelView


class LevelDetector:
    def __init__(self, cfg=None):
        self.cfg = cfg or LevelConfig()
        self._buf = deque(maxlen=self.cfg.buffer_days * self.cfg.bars_per_day)
        self.current = None                  # наклонный канал (Formation | None)
        self._break = BreakState(self.cfg)
        self._registry = LevelRegistry(self.cfg)
        self.awaiting_consolidation = False  # гейт канала после слома
        self._view = None

    def update(self, state):
        if not state.new_5m_closed:
            return self._view
        if state.closed_5m:
            self._buf.append(state.closed_5m[-1])

        bars = list(self._buf)
        a = atr(bars, self.cfg.atr_period)
        tol = self.cfg.tol_atr_mult * a if a > 0 else 0.0
        vsma = volume_sma(bars, self.cfg.vol_sma_period)

        swings_new = self._new_confirmed_swings(bars)

        # 1. Слом активного канала -> сломанная граница уходит в реестр.
        if self.current is not None and not self.current.broken:
            broke = self._break.update(
                bars[-1], self.current.resistance, self.current.support,
                tol, vsma)
            if broke:
                swings_new = swings_new + self._broken_touches(
                    self.current, state.now, bars[-1])
                self.current.broken = True
                self.current.broken_at = state.now
                self.current = None
                self.awaiting_consolidation = True

        # 2. Реестр: затухание + оживление — на каждом закрытии.
        self._registry.update(swings_new, a, vsma, state.now)

        # 3. Канал: строим, если нет активного; после слома ждём проторговку.
        if self.current is None:
            if not self.awaiting_consolidation:
                self.current = self._build(bars, a, tol, state)
            elif is_consolidating(bars, self.cfg):
                self.awaiting_consolidation = False
                self.current = self._build(bars, a, tol, state)

        self._view = LevelView(levels=list(self._registry.levels),
                               channel=self.current, price=state.price,
                               main_frac=self.cfg.main_frac)
        return self._view

    def _new_confirmed_swings(self, bars):
        """Свинги, подтверждённые именно на последнем баре (только новое)."""
        if len(bars) < 2 * self.cfg.swing_n + 1:
            return []
        last_ct = bars[-1].close_time
        return [s for s in find_swings(bars, self.cfg)
                if s.confirmed_at == last_ct]

    def _broken_touches(self, formation, now, bar):
        """Цена сломанной границы -> касание в реестр (помним прошлый уровень)."""
        out = []
        for line in (formation.support, formation.resistance):
            if line is None:
                continue
            out.append(Swing(time=now, price=line.value_at(now),
                             kind=SwingKind.HIGH, confirmed_at=now,
                             volume=bar.volume))
        return out

    def _build(self, bars, a, tol, state):
        if a <= 0:
            return None
        for days in self.cfg.ladder_days:
            window = bars[-days * self.cfg.bars_per_day:]
            if len(window) < 2 * self.cfg.swing_n + 1:
                continue
            swings = find_swings(window, self.cfg)
            highs = [s for s in swings if s.kind == SwingKind.HIGH]
            lows = [s for s in swings if s.kind == SwingKind.LOW]
            f = build_formation(
                highs, lows, atr_value=a, tol=tol,
                flat_slope_atr=self.cfg.flat_slope_atr,
                min_touches=self.cfg.min_touches, window_days=days,
                now=state.now, price=state.price,
                require_containment=self.cfg.require_containment)
            if f.type is not FormationType.NONE:
                self._break = BreakState(self.cfg)   # fresh state for new channel
                return f
        return None
