"""Стратегия «Стрэддл уровня» (двусторонняя у сильного уровня).

Идея юзера (open_signals): когда цена подходит к СИЛЬНОМУ уровню на 0.1·ATR, ставим
ДВЕ встречные ноги одновременно (движок поддерживает hedge — см. Portfolio):

  Подход СНИЗУ к уровню L (L выше цены):
    • сделка 1 (ПРОБОЙ, market) — LONG у L−0.1·ATR;  стоп 0.5·ATR, тейк 1.2·ATR; агрессивный
      трейлинг; если «болтается» > t1_time_bars закрытых 5m — выходим в безубыток (закрытие).
    • сделка 2 (ФЕЙД, limit)   — SHORT-лимитка у L+0.1·ATR; стоп 0.5·ATR, тейк 1.5·ATR; мягкий
      трейлинг. Ловит ложный прокол/откат, пока сделка 1 в моменте может быть в минусе.
  Подход СВЕРХУ — зеркально.

Контракт как у baseline: decide(state, view) -> StrategyDecision(submit, cancel).
Стопы/трейлинг/таймстоп считаются в стратегии (MARKET-закрытие по триггеру 1m-close);
тейки — стоячие reduce-only LIMIT. Одна связка (стрэддл) в работе за раз.
"""
from dataclasses import dataclass, field

from engine.orders import Order, Side, OrderType
from engine.levels.indicators import atr


@dataclass
class StraddleConfig:
    atr_period: int = 14
    min_strength: float = 2.0       # «уровень силы больше 2»
    k_near: float = 0.1             # вход/смещение лимитки от уровня (в ATR)
    # сделка 1 (пробой)
    t1_stop_atr: float = 0.5
    t1_tp_atr: float = 1.2
    t1_trail_atr: float = 0.4       # АГРЕССИВНЫЙ трейлинг
    t1_time_bars: int = 3           # «болтается > 3 закрытых 5m» -> выход в безубыток
    # сделка 2 (фейд)
    enable_fade: bool = True        # False = торгуем ТОЛЬКО пробой (сделка 1), без встречной ноги
    t2_stop_atr: float = 0.5
    t2_tp_atr: float = 1.5
    t2_trail_atr: float = 0.9       # мягкий трейлинг
    t2_wait_bars: int = 6           # сколько закрытых 5m ждём налива лимитки t2, иначе снимаем
    # сайзинг / прочее
    notional_frac: float = 0.3      # доля equity на ногу (две ноги -> до 0.6 экспозиции)
    qty_step: float = 1.0
    cooldown_bars: int = 6          # пауза (закрытых 5m) после полного закрытия связки


@dataclass
class _Leg:
    """Состояние одной ноги стрэддла."""
    kind: str                       # "t1" | "t2"
    side_dir: int                   # +1 long / -1 short
    pos_id: int | None = None       # id позиции (когда налилась)
    limit_oid: int | None = None    # id входной лимитки (для t2, пока не налилась)
    tp_oid: int | None = None       # id стоячего тейка
    fill_px: float = 0.0
    stop_px: float = 0.0
    peak: float = 0.0               # лучшая цена для трейлинга
    bar5_in: int = 0                # _bars5 на входе (для таймстопа t1)
    trail_atr: float = 0.0
    atr_entry: float = 0.0
    armed: bool = False             # позиция реально открыта


class LevelStraddleStrategy:
    def __init__(self, cfg: StraddleConfig | None = None):
        self.cfg = cfg or StraddleConfig()
        self._oid = 0
        self._bars5 = 0
        self._legs: list[_Leg] = []     # активные/ожидающие ноги
        self._cooldown_until = 0
        self.level_px = None            # уровень текущего стрэддла (для viz)

    # ---- публичный контракт ----

    def decide(self, state, view=None):
        from engine.strategy.baseline import StrategyDecision
        self._submit, self._cancel = [], []
        if state.new_5m_closed:
            self._bars5 += 1
        p = state.price
        a = atr(state.closed_5m, self.cfg.atr_period)
        if a <= 0:
            return StrategyDecision(self._submit, self._cancel)

        self._sync_fills(state)         # подхватить налившиеся позиции (market t1 / limit t2)
        self._manage(state, p, a)       # трейлинг / стоп / тейк-тайм / таймстоп
        if not self._legs and self._bars5 >= self._cooldown_until and view is not None:
            self._try_open(state, view, p, a)
        return StrategyDecision(self._submit, self._cancel)

    @property
    def viz_stop(self):
        for lg in self._legs:
            if lg.armed:
                return lg.stop_px
        return None

    @property
    def viz_target(self):
        return self.level_px

    # ---- открытие стрэддла ----

    def _try_open(self, state, view, p, a):
        sig = self._signal(view, p, a)
        if sig is None:
            return
        level_px, approach = sig            # approach=+1 подход снизу (уровень выше), -1 сверху
        self.level_px = level_px
        near = self.cfg.k_near * a
        qty = self._qty(state.equity, p)
        if qty <= 0:
            return

        if approach > 0:                    # уровень ВЫШЕ: сделка1 LONG (пробой), сделка2 SHORT (фейд)
            t1_side, t2_side = Side.BUY, Side.SELL
            t2_limit = level_px + near
        else:                               # уровень НИЖЕ: сделка1 SHORT, сделка2 LONG
            t1_side, t2_side = Side.SELL, Side.BUY
            t2_limit = level_px - near

        # сделка 1 — market (пробой по направлению движения)
        self._order(t1_side, 0.0, qty, OrderType.MARKET, tag="t1")
        self._legs.append(_Leg(kind="t1", side_dir=(1 if t1_side == Side.BUY else -1),
                               trail_atr=self.cfg.t1_trail_atr))
        # сделка 2 — встречная лимитка (фейд) за уровнем на 0.1·ATR (если включена)
        if self.cfg.enable_fade:
            o2 = self._order(t2_side, t2_limit, qty, OrderType.LIMIT, tag="t2")
            self._legs.append(_Leg(kind="t2", side_dir=(1 if t2_side == Side.BUY else -1),
                                   limit_oid=o2.id, fill_px=t2_limit, bar5_in=self._bars5,
                                   trail_atr=self.cfg.t2_trail_atr))

    def _signal(self, view, p, a):
        """(level_px, approach) если цена в k_near·ATR от СИЛЬНОГО уровня. approach:
        +1 — уровень выше цены (подход снизу), -1 — ниже (подход сверху)."""
        near = self.cfg.k_near * a
        cands = []
        for lv in view.levels:
            if lv.strength <= self.cfg.min_strength:
                continue
            d = abs(lv.price - p)
            if d <= near:
                cands.append((d, lv.price, 1 if lv.price >= p else -1))
        if not cands:
            return None
        _, level_px, approach = min(cands, key=lambda c: c[0])
        return level_px, approach

    # ---- подхват налитых позиций ----

    def _sync_fills(self, state):
        owned_ids = {lg.pos_id for lg in self._legs if lg.pos_id is not None}
        for lg in self._legs:
            if lg.armed:
                continue
            # ищем свежую позицию с тегом ноги, ещё не привязанную
            for pos in state.positions:
                if pos.tag == lg.kind and pos.id not in owned_ids:
                    lg.pos_id = pos.id
                    lg.fill_px = pos.entry_price
                    lg.armed = True
                    lg.peak = pos.entry_price
                    lg.bar5_in = self._bars5
                    lg.atr_entry = atr(state.closed_5m, self.cfg.atr_period)
                    self._setup_leg(lg, pos)
                    owned_ids.add(pos.id)
                    break

    def _setup_leg(self, lg, pos):
        a = lg.atr_entry
        stop_d = (self.cfg.t1_stop_atr if lg.kind == "t1" else self.cfg.t2_stop_atr) * a
        tp_d = (self.cfg.t1_tp_atr if lg.kind == "t1" else self.cfg.t2_tp_atr) * a
        lg.stop_px = lg.fill_px - lg.side_dir * stop_d
        tp_px = lg.fill_px + lg.side_dir * tp_d
        tp_side = Side.SELL if lg.side_dir > 0 else Side.BUY
        o = self._order(tp_side, tp_px, pos.qty, OrderType.LIMIT,
                        reduce_only=True, target_position_id=pos.id, tag=lg.kind + "_tp")
        lg.tp_oid = o.id

    # ---- управление открытыми ногами ----

    def _manage(self, state, p, a):
        had_legs = bool(self._legs)
        alive = []
        for lg in self._legs:
            if not lg.armed:
                # ждём налива входной лимитки t2 ограниченное время, иначе снимаем
                if self._bars5 - lg.bar5_in > self.cfg.t2_wait_bars:
                    if lg.limit_oid is not None:
                        self._cancel.append(lg.limit_oid)
                    continue                      # выкидываем неналитую ногу
                alive.append(lg)
                continue
            pos = self._find(state, lg.pos_id)
            if pos is None:                       # позиция закрылась (тейком налилась) -> нога готова
                if lg.tp_oid is not None:
                    pass                          # тейк уже исполнен/снят движком
                continue                          # выкидываем ногу
            # трейлинг
            if lg.side_dir > 0:
                lg.peak = max(lg.peak, p)
                trail = lg.peak - lg.trail_atr * a
                cur_stop = max(lg.stop_px, trail)
            else:
                lg.peak = min(lg.peak, p)
                trail = lg.peak + lg.trail_atr * a
                cur_stop = min(lg.stop_px, trail)
            lg.stop_px = cur_stop

            # таймстоп сделки 1: «болтается» > t1_time_bars -> выход в безубыток (market-закрытие)
            if lg.kind == "t1" and self._bars5 - lg.bar5_in > self.cfg.t1_time_bars:
                self._close_leg(lg, pos, "t1_time_be")
                continue
            # стоп / трейлинг-стоп (market по триггеру 1m-close)
            if lg.side_dir * (p - cur_stop) <= 0:
                self._close_leg(lg, pos, lg.kind + "_stop")
                continue
            alive.append(lg)

        self._legs = alive
        if had_legs and not self._legs:           # связка ТОЛЬКО ЧТО полностью закрылась -> кулдаун
            self._cooldown_until = self._bars5 + self.cfg.cooldown_bars
            self.level_px = None

    def _close_leg(self, lg, pos, tag):
        side = Side.SELL if pos.side == Side.BUY else Side.BUY
        self._order(side, 0.0, pos.qty, OrderType.MARKET,
                    reduce_only=True, target_position_id=pos.id, tag=tag)
        if lg.tp_oid is not None:
            self._cancel.append(lg.tp_oid)
            lg.tp_oid = None

    # ---- хелперы ----

    def _find(self, state, pos_id):
        for pos in state.positions:
            if pos.id == pos_id:
                return pos
        return None

    def _qty(self, equity, price):
        import math
        raw = self.cfg.notional_frac * equity / price
        step = self.cfg.qty_step
        return math.floor(raw / step) * step if step > 0 else raw

    def _order(self, side, price, qty, otype, reduce_only=False,
               target_position_id=None, tag=""):
        self._oid += 1
        o = Order(id=self._oid, side=side, price=price, qty=qty, type=otype,
                  reduce_only=reduce_only, target_position_id=target_position_id, tag=tag)
        self._submit.append(o)
        return o
