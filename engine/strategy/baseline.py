"""Baseline-стратегия «Отскок с разворотом по пробою» (Спек №4).

Конечный автомат поверх (MarketState, LevelView):

    FLAT ──вход налился──► BOUNCE ──цель──► COOLDOWN/FLAT
                              │
                          стоп сквозь уровень (до безубытка)
                              ▼
                        ARMED_BREAKOUT ──подтверждение (Вариант Б)──► BREAKOUT ──трейлинг/цель──► COOLDOWN/FLAT

Одна позиция в каждый момент. Тип ордера определяется стороной (Спек №4, §8):
выгодная сторона (вход на отскок, тейк-профиты) = LIMIT-мейкер; невыгодная/догоняющая
(стопы, безубыток, трейлинг, вход в пробой) = MARKET-тейкер + слиппедж.
"""
import math
from dataclasses import dataclass, field

from engine.orders import Order, Side, OrderType
from engine.levels.indicators import atr

# Состояния конечного автомата
FLAT = "flat"
BOUNCE = "bounce"
ARMED = "armed_breakout"
BREAKOUT = "breakout"
COOLDOWN = "cooldown"


@dataclass
class StrategyDecision:
    """Что стратегия просит сделать движок на этом шаге."""
    submit: list = field(default_factory=list)   # list[Order]
    cancel: list = field(default_factory=list)   # list[int] (order ids)


class BaselineStrategy:
    def __init__(self, cfg):
        self.cfg = cfg
        self.fsm = FLAT
        self._oid = 0
        self._bars5 = 0                  # счётчик закрытых 5m с начала прогона

        # ссылки на ордера/позицию
        self.entry_oid = None            # стоящая лимитка входа (FLAT)
        self.entry_px = None             # её цена
        self.entry_side = None           # её сторона
        self.target_oid = None           # стоящая лимитка-цель (BOUNCE/BREAKOUT)
        self.pos_id = None               # id текущей позиции

        # параметры текущей сделки
        self.side_dir = 0                # +1 long / −1 short (позиции)
        self.level_px = None             # цена отрабатываемого уровня
        self.fill_px = None              # фактическая цена входа
        self.atr_entry = 0.0             # ATR на момент входа (для целей/стопов)
        self.target_px = None
        self.stop_px = None
        self.be_done = False
        self.pos_bar5 = 0                # _bars5 на входе (для time-stop)
        self.peak = None                 # лучшая цена для трейлинга (BREAKOUT)

        # ARMED / BREAKOUT
        self.breakout_dir = 0            # +1 пробой вверх / −1 вниз
        self.arm_bar5 = 0
        self.breakout_pending = False    # ждём налив market-входа в пробой

        # COOLDOWN
        self.cooldown_level = None

    # ---- публичный контракт ----

    def decide(self, state, view) -> StrategyDecision:
        self._submit = []
        self._cancel = []
        if state.new_5m_closed:
            self._bars5 += 1

        p = state.price
        a = atr(state.closed_5m, self.cfg.atr_period)
        if view is None or a <= 0.0:
            return StrategyDecision(self._submit, self._cancel)

        {FLAT: self._flat, BOUNCE: self._bounce, ARMED: self._armed,
         BREAKOUT: self._breakout, COOLDOWN: self._cooldown}[self.fsm](state, view, p, a)
        return StrategyDecision(self._submit, self._cancel)

    @property
    def viz_stop(self):
        return self.stop_px if self.fsm in (BOUNCE, BREAKOUT) else None

    @property
    def viz_target(self):
        return self.target_px if self.fsm in (BOUNCE, BREAKOUT) else None

    # ---- состояния ----

    def _flat(self, state, view, p, a):
        # вход налился на этом шаге?
        if state.positions:
            self._enter_bounce(state.positions[0], a)
            return

        info = self._nearest(view, p)
        if info is None:
            self._cancel_entry()
            return
        near, s_norm = info
        in_zone = abs(p - near.price) <= self.cfg.prox_atr * a
        strong = s_norm >= self._main_frac(view)
        if not (in_zone and strong):
            self._cancel_entry()
            return

        # сторона фейда: уровень выше -> продаём сопротивление; ниже -> покупаем поддержку
        if p <= near.price:
            side, off = Side.SELL, +self.cfg.entry_offset_atr * a
        else:
            side, off = Side.BUY, -self.cfg.entry_offset_atr * a
        entry_px = near.price + off

        qty = self._qty(state.equity, p)
        if qty <= 0:
            self._cancel_entry()
            return

        # держим/переставляем лимитку входа
        if (self.entry_oid is None or self.entry_side != side
                or abs(self.entry_px - entry_px) > 1e-12):
            self._cancel_entry()
            o = self._order(side, entry_px, qty, OrderType.LIMIT, tag="bounce")
            self.entry_oid, self.entry_px, self.entry_side = o.id, entry_px, side

    def _bounce(self, state, view, p, a):
        pos = self._pos(state)
        if pos is None:                       # лимитка-цель налилась -> прибыль
            self._go_cooldown(self.level_px)
            return

        # безубыток после половины пути
        favor = self.side_dir * (p - self.fill_px)
        half = self.cfg.breakeven_frac * self.cfg.target_atr * self.atr_entry
        if not self.be_done and favor >= half:
            self.stop_px = self.fill_px + self.side_dir * self.cfg.be_buffer_atr * self.atr_entry
            self.be_done = True

        if self._time_stopped():
            self._market_close(pos, "bounce_time")
            self._go_cooldown(self.level_px)
            return

        # стоп (market по триггеру 1m-close)
        if self.side_dir * (p - self.stop_px) <= 0:
            self._market_close(pos, "bounce_stop")
            if not self.be_done:              # выбило сквозь уровень -> ждём подтверждения пробоя
                self._go_armed(-self.side_dir, self.level_px)
            else:                             # сполз к безубытку -> уровень отработан
                self._go_cooldown(self.level_px)

    def _armed(self, state, view, p, a):
        # ложный пробой: цена вернулась внутрь
        if self.breakout_dir * (p - self.level_px) < -self.cfg.re_enter_atr * a:
            self._go_cooldown(self.level_px)
            return
        waited = self._bars5 - self.arm_bar5
        if waited > self.cfg.arm_window:
            self._go_cooldown(self.level_px)
            return
        if state.new_5m_closed and waited >= 1:
            c = state.closed_5m[-1].close
            slope = self._slope(state)
            thr = self.level_px + self.breakout_dir * self.cfg.break_atr * a
            confirmed = ((self.breakout_dir > 0 and c > thr and slope > 0)
                         or (self.breakout_dir < 0 and c < thr and slope < 0))
            if confirmed:
                qty = self._qty(state.equity, p)
                if qty <= 0:
                    self._go_cooldown(self.level_px)
                    return
                side = Side.BUY if self.breakout_dir > 0 else Side.SELL
                self._order(side, 0.0, qty, OrderType.MARKET, tag="breakout")
                self.fsm = BREAKOUT
                self.pos_id = None
                self.breakout_pending = True

    def _breakout(self, state, view, p, a):
        if self.breakout_pending:
            if not state.positions:
                return                        # ждём налив market-входа в пробой
            self._setup_breakout(state.positions[0], view, a)
            return
        pos = self._pos(state)
        if pos is None:                       # цель-лимитка налилась -> прибыль
            self._go_cooldown(self.level_px)
            return

        bdir = self.breakout_dir
        self.peak = max(self.peak, p) if bdir > 0 else min(self.peak, p)
        trail = self.peak - bdir * self.cfg.trail_atr * a
        cur_stop = max(self.stop_px, trail) if bdir > 0 else min(self.stop_px, trail)

        if self._time_stopped():
            self._market_close(pos, "breakout_time")
            self._go_cooldown(self.level_px)
            return
        if bdir * (p - cur_stop) <= 0:        # трейлинг/стоп (market)
            self._market_close(pos, "breakout_stop")
            self._go_cooldown(self.level_px)

    def _cooldown(self, state, view, p, a):
        info = self._nearest(view, p)
        if info is None:
            self.fsm = FLAT
            return
        near, _ = info
        left = abs(p - self.cooldown_level) > self.cfg.exit_zone_atr * a
        changed = abs(near.price - self.cooldown_level) > 1e-12
        if left or changed:
            self.fsm = FLAT

    # ---- переходы / сетап сделок ----

    def _enter_bounce(self, pos, a):
        self.fsm = BOUNCE
        self.entry_oid = self.entry_px = self.entry_side = None
        self.pos_id = pos.id
        self.side_dir = +1 if pos.side == Side.BUY else -1
        self.fill_px = pos.entry_price
        self.level_px = pos.entry_price       # вошли на линии уровня
        self.atr_entry = a
        self.be_done = False
        self.pos_bar5 = self._bars5
        self.target_px = self.fill_px + self.side_dir * self.cfg.target_atr * a
        self.stop_px = self.fill_px - self.side_dir * self.cfg.stop_atr * a
        side = Side.SELL if self.side_dir > 0 else Side.BUY
        o = self._order(side, self.target_px, pos.qty, OrderType.LIMIT,
                        reduce_only=True, target_position_id=pos.id, tag="bounce_target")
        self.target_oid = o.id

    def _setup_breakout(self, pos, view, a):
        self.breakout_pending = False
        self.pos_id = pos.id
        bdir = self.breakout_dir
        self.side_dir = bdir
        self.fill_px = pos.entry_price
        self.atr_entry = a
        self.pos_bar5 = self._bars5
        self.peak = pos.entry_price
        nxt = self._next_level(view, self.fill_px, bdir)
        dist = abs(nxt.price - self.fill_px) if nxt else 0.0
        far = max(self.cfg.breakout_target_atr * a, dist)
        self.target_px = self.fill_px + bdir * far
        self.stop_px = self.level_px - bdir * self.cfg.break_stop_atr * a
        side = Side.SELL if bdir > 0 else Side.BUY
        o = self._order(side, self.target_px, pos.qty, OrderType.LIMIT,
                        reduce_only=True, target_position_id=pos.id, tag="breakout_target")
        self.target_oid = o.id

    def _go_armed(self, breakout_dir, level_px):
        self.fsm = ARMED
        self.breakout_dir = breakout_dir
        self.level_px = level_px
        self.arm_bar5 = self._bars5
        self._reset_trade()

    def _go_cooldown(self, level_px):
        self.cooldown_level = level_px
        self._reset_trade()
        self.fsm = COOLDOWN if self.cfg.cooldown_enabled else FLAT

    def _market_close(self, pos, tag):
        side = Side.SELL if pos.side == Side.BUY else Side.BUY
        self._order(side, 0.0, pos.qty, OrderType.MARKET,
                    reduce_only=True, target_position_id=pos.id, tag=tag)
        if self.target_oid is not None:
            self._cancel.append(self.target_oid)
            self.target_oid = None

    def _reset_trade(self):
        self.pos_id = None
        self.target_oid = None
        self.be_done = False
        self.peak = None
        self.breakout_pending = False

    # ---- хелперы ----

    def _time_stopped(self):
        return (self.cfg.enable_time_stop
                and self._bars5 - self.pos_bar5 > self.cfg.max_bars_in_trade)

    def _pos(self, state):
        for pos in state.positions:
            if pos.id == self.pos_id:
                return pos
        return None

    def _main_frac(self, view):
        return self.cfg.main_frac if self.cfg.main_frac is not None else view.main_frac

    def _nearest(self, view, p):
        """(ближайший уровень, его нормированная сила) или None."""
        levels = view.levels
        if not levels:
            return None
        max_s = max(lv.strength for lv in levels)
        near = min(levels, key=lambda lv: abs(lv.price - p))
        s_norm = near.strength / max_s if max_s > 0 else 0.0
        return near, s_norm

    def _next_level(self, view, price, direction):
        """Ближайший уровень строго в сторону `direction` (+1 выше / −1 ниже)."""
        cands = [lv for lv in view.levels if (lv.price - price) * direction > 0]
        if not cands:
            return None
        return min(cands, key=lambda lv: abs(lv.price - price))

    def _slope(self, state):
        c = state.closed_5m
        k = self.cfg.mom_lookback
        if len(c) < k + 1:
            return 0
        d = c[-1].close - c[-1 - k].close
        return 1 if d > 0 else (-1 if d < 0 else 0)

    def _qty(self, equity, price):
        raw = self.cfg.position_notional_frac * equity / price
        step = self.cfg.qty_step
        return math.floor(raw / step) * step if step > 0 else raw

    def _cancel_entry(self):
        if self.entry_oid is not None:
            self._cancel.append(self.entry_oid)
            self.entry_oid = self.entry_px = self.entry_side = None

    def _order(self, side, price, qty, otype, reduce_only=False,
               target_position_id=None, tag=""):
        self._oid += 1
        o = Order(id=self._oid, side=side, price=price, qty=qty, type=otype,
                  reduce_only=reduce_only, target_position_id=target_position_id, tag=tag)
        self._submit.append(o)
        return o
