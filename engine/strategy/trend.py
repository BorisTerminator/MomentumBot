"""Трендовая (канальная, Turtle-style) стратегия long/short — кандидат в прибыльный
эталон для RL. Адаптивная: всё в барах/каналах, не в абсолютной цене.

Решает ТОЛЬКО на 5m-закрытии:
- Вход (будучи плоским): close пробил макс entry_n баров вверх -> LONG; мин вниз -> SHORT.
  Канал берётся по барам ДО закрывшегося -> повторный вход требует НОВОГО экстремума.
- Выход: close пробил противоположный короткий канал exit_n (адаптивный трейлинг по структуре,
  а не узкий ATR). Выход и сразу разворот (SAR) — как в классическом Turtle.
- Опциональный режим-фильтр по MA: лонги только выше, шорты только ниже.

Ордера — MARKET (taker+слиппедж): пробой нельзя честно взять лимитом (Спек №4 §8). Налив на
следующем 1m-баре по open±слиппедж. Контракт: decide(state, view=None) -> StrategyDecision.

ВАЖНО (диагностика на DOGE 2025-26, trend_diag.py): шорты структурно текут — крипто-падения
грайндовые, узкий выход выбивает шорт на каждом отскоке (шорты −15пп при −72% рынка), лонги
ловят резкие ралли (+37пп). Поэтому дефолт allow_short=False (long-only): на честном движке
+40% (пессим. косты), просадка −16% против +18%/−51% у long/short. allow_short — ручка для
другого режима / RL.
"""
import math
from collections import deque
from dataclasses import dataclass

from engine.orders import Order, Side, OrderType
from engine.strategy.baseline import StrategyDecision

FLAT, LONG, SHORT = "flat", "long", "short"


@dataclass
class TrendConfig:
    entry_n: int = 8064          # окно пробоя входа (5m-бары); 8064 = 28 дней
    exit_n: int = 288            # противоположный короткий канал выхода; 288 = 1 день
    use_filter: bool = False     # режим-фильтр по MA
    filter_ma: int = 1152        # период MA фильтра (4 дня)
    allow_short: bool = False    # дефолт long-only (шорты текут на грайнд-даунах; см. docstring)
    notional_frac: float = 1.0   # размер = доля equity
    qty_step: float = 1.0


class TrendStrategy:
    def __init__(self, cfg: TrendConfig):
        self.cfg = cfg
        self.fsm = FLAT
        self._oid = 0
        self._bars = deque(maxlen=max(cfg.entry_n, cfg.exit_n, cfg.filter_ma) + 2)
        self.don_hi = self.don_lo = None
        self.exit_hi = self.exit_lo = None
        self.ma = None
        self.pos_id = None

    def decide(self, state, view=None) -> StrategyDecision:
        self._submit, self._cancel = [], []
        if not (state.new_5m_closed and state.closed_5m):
            return StrategyDecision(self._submit, self._cancel)
        self._bars.append(state.closed_5m[-1])
        self._recompute()
        if self.don_hi is None:               # прогрев
            return StrategyDecision(self._submit, self._cancel)

        p = state.price
        # 1) выход по противоположному каналу
        pos = self._pos(state)
        if pos is not None:
            if self.fsm == LONG and p < self.exit_lo:
                self._close(pos)
            elif self.fsm == SHORT and p > self.exit_hi:
                self._close(pos)
        # 2) вход по пробою (будучи плоским; в т.ч. сразу после выхода = разворот)
        if self.fsm == FLAT and not (pos is not None and self._still_open(state, pos)):
            self._try_enter(state, p)
        return StrategyDecision(self._submit, self._cancel)

    # ---- расчёт каналов ----

    def _recompute(self):
        c = self.cfg
        bars = list(self._bars)
        if len(bars) < c.entry_n + 1:
            self.don_hi = None
            return
        ref = bars[:-1]                       # без только что закрытого (он — триггер)
        ent = ref[-c.entry_n:]
        self.don_hi = max(b.high for b in ent)
        self.don_lo = min(b.low for b in ent)
        ex = ref[-c.exit_n:]
        self.exit_hi = max(b.high for b in ex)
        self.exit_lo = min(b.low for b in ex)
        if c.use_filter and len(bars) >= c.filter_ma:
            self.ma = sum(b.close for b in bars[-c.filter_ma:]) / c.filter_ma
        else:
            self.ma = None

    # ---- входы / выходы ----

    def _try_enter(self, state, p):
        c = self.cfg
        long_ok = (self.ma is None) or (p > self.ma)
        short_ok = (self.ma is None) or (p < self.ma)
        if p > self.don_hi and long_ok:
            self._enter(state, Side.BUY, p)
        elif c.allow_short and p < self.don_lo and short_ok:
            self._enter(state, Side.SELL, p)

    def _enter(self, state, side, p):
        qty = self._qty(state.equity, p)
        if qty <= 0:
            return
        self._order(side, qty, "trend_long" if side == Side.BUY else "trend_short")
        self.fsm = LONG if side == Side.BUY else SHORT
        self.pos_id = None

    def _close(self, pos):
        side = Side.SELL if pos.side == Side.BUY else Side.BUY
        tag = "trend_exit_long" if pos.side == Side.BUY else "trend_exit_short"
        self._order(side, pos.qty, tag, reduce_only=True, target_position_id=pos.id)
        self.fsm = FLAT
        self.pos_id = None

    # ---- состояние ----

    def _pos(self, state):
        if self.pos_id is None and state.positions:
            self.pos_id = state.positions[0].id
        for pos in state.positions:
            if pos.id == self.pos_id:
                return pos
        return None

    def _still_open(self, state, pos):
        return any(x.id == pos.id for x in state.positions)

    def _qty(self, equity, price):
        raw = self.cfg.notional_frac * equity / price
        step = self.cfg.qty_step
        return math.floor(raw / step) * step if step > 0 else raw

    def _order(self, side, qty, tag, reduce_only=False, target_position_id=None):
        self._oid += 1
        self._submit.append(Order(
            id=self._oid, side=side, price=0.0, qty=qty, type=OrderType.MARKET,
            reduce_only=reduce_only, target_position_id=target_position_id, tag=tag))
