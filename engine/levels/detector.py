"""Оркестратор уровней: буфер истории, лестница окон, держим до слома."""
from collections import deque

from engine.levels.config import LevelConfig
from engine.levels.indicators import atr, volume_sma
from engine.levels.swings import find_swings
from engine.levels.formation import build_formation
from engine.levels.breaks import BreakState, flip_role
from engine.levels.types import SwingKind, FormationType


class LevelDetector:
    def __init__(self, cfg=None):
        self.cfg = cfg or LevelConfig()
        self._buf = deque(maxlen=self.cfg.buffer_days * self.cfg.bars_per_day)
        self.current = None
        self._break = BreakState(self.cfg)
        self._retired = []          # list[RetiredLevel]

    def update(self, state):
        if not state.new_5m_closed:
            return self.current
        if state.closed_5m:
            self._buf.append(state.closed_5m[-1])

        bars = list(self._buf)
        a = atr(bars, self.cfg.atr_period)
        tol = self.cfg.tol_atr_mult * a if a > 0 else 0.0
        vsma = volume_sma(bars, self.cfg.vol_sma_period)

        # 1. If we hold a formation, check for a break first.
        if self.current is not None and not self.current.broken:
            broke = self._break.update(
                bars[-1], self.current.resistance, self.current.support,
                tol, vsma)
            if broke:
                self._retire(self.current)
                self.current.broken = True
                self.current.broken_at = state.now
                self.current = None
            else:
                return self.current

        # 2. No active formation -> try to build via the lookback ladder.
        self.current = self._build(bars, a, tol, state)
        return self.current

    def _retire(self, formation):
        now = formation.broken_at or 0
        if formation.support is not None:
            self._retired.append(flip_role(formation.support, SwingKind.LOW))
        if formation.resistance is not None:
            self._retired.append(flip_role(formation.resistance, SwingKind.HIGH))
        self._prune_retired(now)

    def _prune_retired(self, now):
        ttl = self.cfg.retired_ttl_bars * 300_000
        self._retired = [r for r in self._retired if now - r.retired_at <= ttl]

    def _seed_lines(self):
        highs = [r.line for r in self._retired if r.kind == SwingKind.HIGH]
        lows = [r.line for r in self._retired if r.kind == SwingKind.LOW]
        return highs, lows

    def _build(self, bars, a, tol, state):
        if a <= 0:
            return None
        seeds_high, seeds_low = self._seed_lines()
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
                seeds_high=seeds_high, seeds_low=seeds_low,
                require_containment=self.cfg.require_containment)
            if f.type is not FormationType.NONE:
                self._break = BreakState(self.cfg)   # fresh state for new formation
                return f
        return None
