"""Реестр горизонтальных уровней с силой и памятью (Спек №2.1, §4).

Инкрементально и детерминированно: затухание -> касания/оживление -> слияние
-> чистка -> ограничение. Работает по закрытиям 5m.
"""
from engine.levels.types import HLevel


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class LevelRegistry:
    def __init__(self, cfg):
        self.cfg = cfg
        self.levels = []          # list[HLevel]

    def update(self, swings_new, atr, vol_sma, now):
        """Один шаг реестра на закрытии 5m. Возвращает текущий список уровней."""
        cfg = self.cfg
        decay = 0.5 ** (1.0 / cfg.decay_half_life_bars)
        for lv in self.levels:
            lv.strength *= decay

        tol = cfg.cluster_tol_atr_mult * atr if atr > 0 else 0.0
        for s in swings_new:
            w = self._weight(s.volume, vol_sma)
            self._ingest(s.price, w, now, tol)

        self._merge(tol)
        self._prune()
        self._cap()
        return self.levels

    def _weight(self, volume, vol_sma):
        ratio = volume / vol_sma if vol_sma > 0 else 1.0
        return _clamp(ratio, self.cfg.vol_weight_floor, self.cfg.vol_weight_cap)

    def _ingest(self, price, w, now, tol):
        nearest = None
        best = None
        for lv in self.levels:
            d = abs(lv.price - price)
            if best is None or d < best:
                best, nearest = d, lv
        if nearest is not None and best <= tol:
            total = nearest.strength + w
            if total > 0:
                nearest.price = (nearest.price * nearest.strength
                                 + price * w) / total
            nearest.strength = total
            nearest.touches += 1
            nearest.last_touch = now
        else:
            self.levels.append(HLevel(price=price, strength=w, touches=1,
                                      last_touch=now, created_at=now))

    def _merge(self, tol):
        if tol <= 0 or len(self.levels) < 2:
            return
        self.levels.sort(key=lambda lv: lv.price)
        merged = [self.levels[0]]
        for lv in self.levels[1:]:
            prev = merged[-1]
            if lv.price - prev.price <= tol:
                total = prev.strength + lv.strength
                if total > 0:
                    prev.price = (prev.price * prev.strength
                                  + lv.price * lv.strength) / total
                prev.strength = total
                prev.touches += lv.touches
                prev.last_touch = max(prev.last_touch, lv.last_touch)
                prev.created_at = min(prev.created_at, lv.created_at)
            else:
                merged.append(lv)
        self.levels = merged

    def _prune(self):
        self.levels = [lv for lv in self.levels
                       if lv.strength >= self.cfg.prune_strength]

    def _cap(self):
        if len(self.levels) <= self.cfg.max_levels:
            return
        self.levels.sort(key=lambda lv: (-lv.strength, lv.price))
        self.levels = self.levels[:self.cfg.max_levels]

    # --- ранг ---
    def max_strength(self):
        return max((lv.strength for lv in self.levels), default=0.0)

    def is_main(self, lv):
        ms = self.max_strength()
        return ms > 0 and lv.strength / ms >= self.cfg.main_frac
