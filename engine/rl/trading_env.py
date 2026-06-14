"""TradingEnv — RL-обёртка (gymnasium) над движком Environment (Шаг 5).

Слои разделены намеренно:
  • Environment + *Config  — ДВИЖОК и его гиперпараметры (комиссии, фичи, эпизоды);
  • RewardConfig           — НАГРАДА и поведение агента (правится отдельно);
  • TradingEnv             — тонкий адаптер «действие → ордер», «событие → награда».
"""
import random
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from engine.environment import Environment
from engine.levels.indicators import atr, volume_sma
from engine.orders import Order, OrderType, Side


@dataclass
class RewardConfig:
    """Параметры награды и поведения RL-агента (правятся отдельно от движка)."""
    position_frac: float = 0.95      # доля equity на вход (MARKET)
    # --- коэффициент активности рынка (ATR% + относит. объём), НЕ константа ---
    use_market_koeff: bool = True    # масштабировать награду активностью рынка?
    koeff_min: float = 3.0           # масштаб в тихом рынке (низкий ATR/объём)
    koeff_max: float = 20.0          # масштаб в волатильном рынке (высокий ATR/объём)
    koeff_const: float = 5.0         # если use_market_koeff=False — фикс. масштаб
    # --- ветвление награды на закрытии ---
    min_hold_5m: int = 5             # минимум закрытых 5m в позиции; раньше = «дёрганье»
    early_loss_penalty: float = 5.0  # БОЛЬШОЙ штраф за убыточный ранний выход
    win_bonus: float = 1.0           # бонус за прибыльное закрытие
    loss_malus: float = 0.3          # штраф за убыточное (но не раннее) закрытие
    idle_penalty_scale: float = 1.0  # масштаб растущего штрафа за простой во флэте


class TradingEnv(gym.Env):
    """RL-обёртка (gym.Env) над движком `Environment`.

    Действие (Discrete 3) — целевая сторона:
      0 = ждать / держать
      1 = LONG-намерение   (флэт → открыть лонг; в лонге → держать; в шорте → закрыть)
      2 = SHORT-намерение  (флэт → открыть шорт; в шорте → держать; в лонге → закрыть)
    ДОБОР НЕВОЗМОЖЕН: тык в свою сторону в позиции = no-op (защита от удвоения).
    Бессмысленные действия прячутся маской `action_masks()` (для MaskablePPO).

    observation = вектор фич (он уже несёт состояние позиции: pos_side/pos_upnl/pos_bars).
    Эпизод стартует со случайной 5m-свечи train (`reset`) и длится `episode_bars`.
    """
    metadata = {"render_modes": []}

    def __init__(self, env: Environment, reward_config: RewardConfig | None = None):
        super().__init__()
        self.env = env
        self.cfg = reward_config or RewardConfig()

        self.action_space = spaces.Discrete(3)
        dim = env.feature_dim                          # длина вектора фич (= 23 по дефолту)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(dim,), dtype=np.float32)
        self._oid = 0
        self._reset_episode_state()

    # --- внутреннее состояние эпизода ---

    def _reset_episode_state(self):
        self._last_state = None
        self._last_view = None
        self._in_position = False
        self._entry_price = None
        self._side = 0              # +1 лонг, -1 шорт, 0 флэт
        self._pos_5m_bars = 0       # закрытых 5m в текущей позиции (для штрафа за дёрганье)
        self._idle_5m_bars = 0      # закрытых 5m во флэте (для штрафа за простой)

    # --- коэффициент активности рынка (причинный: только закрытое прошлое) ---

    def _market_koeff(self, state):
        """Масштаб награды из режима рынка ∈ [koeff_min, koeff_max].

        Это НЕ прогноз будущего, а характеристика ТЕКУЩЕГО режима по истории:
        активность = смесь ATR% (амплитуда) и относительного объёма (rvol).
        Тихий рынок → koeff_min (награда меньше), волатильный → koeff_max (больше).
        """
        c = self.cfg
        if not c.use_market_koeff:
            return c.koeff_const
        closed = state.closed_5m
        if not closed:
            return c.koeff_min
        fc = self.env.feature_config
        px = closed[-1].close
        a = atr(closed, fc.atr_period)
        atr_pct = min(100 * a / px, 5.0) / 5.0 if px > 0 else 0.0      # 0..1
        vsma = volume_sma(closed, fc.vol_sma_period)
        rvol = min(closed[-1].volume / vsma, 5.0) / 5.0 if vsma > 0 else 0.0  # 0..1
        activity = 0.5 * atr_pct + 0.5 * rvol                          # 0..1
        return c.koeff_min + (c.koeff_max - c.koeff_min) * activity

    # --- НАГРАДА (ветвление по событию перехода позиции) ---

    def reward(self, event, uPNL, koeff):
        c = self.cfg
        if event == "hold_flat":
            # мягкий растущий штраф за простой: ~−5 к 5-му дню ожидания входа
            return -c.idle_penalty_scale * ((self._idle_5m_bars ** 2 / 288) / (288 * 5))

        side = 1 if uPNL > 0 else -1
        base = (np.exp(uPNL) ** (4 / 5) - 4) * (koeff / 5) * side

        if event in ("open", "hold_pos"):
            return base                              # TODO: пер-степ награда за удержание

        # event == "close":
        if uPNL > 0:
            return base + c.win_bonus                # прибыль → обычная награда + бонус
        if self._pos_5m_bars < c.min_hold_5m:
            return -c.early_loss_penalty             # убыток И рано → БОЛЬШОЙ штраф (не дёргайся)
        return base - c.loss_malus                   # убыток, но выждал → обычная награда

    # --- маска допустимых действий (для action masking / MaskablePPO) ---

    def action_masks(self):
        """Булева маска [wait, long, short] для ТЕКУЩЕГО состояния.
        Прячет добор в свою сторону (он всё равно no-op), оставляя осмысленные ходы."""
        if not self._in_position:
            return np.array([True, True, True])      # флэт: жди / открой лонг / открой шорт
        if self._side > 0:                           # в лонге: 1 — добор (прячем); 2 — закрыть
            return np.array([True, False, True])
        return np.array([True, True, False])         # в шорте: 2 — добор (прячем); 1 — закрыть

    # --- gym API ---

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and options.get("mode") == "sequential":
            # детерминированный прогон по всему ряду (валидация/оценка)
            state, view, features = self.env.reset_sequential()
        else:
            # случайный старт эпизода; seed → воспроизводимость, иначе новый отрезок
            rng = random.Random(int(self.np_random.integers(2**31)))
            state, view, features = self.env.reset_episode(rng)
        self._reset_episode_state()
        self._last_state, self._last_view = state, view
        self._in_position = bool(state.positions) if state else False
        return self._obs(features), {}

    def step(self, action):
        was_in_pos = self._in_position

        orders, intent = self._orders_for(int(action), was_in_pos)
        self.env.submit(orders)
        state, view, features = self.env.step()        # ордера наливаются здесь (next bar)
        self._last_state, self._last_view = state, view
        now_in_pos = bool(state.positions)

        if not was_in_pos and now_in_pos:              # открылись
            pos = state.positions[0]
            self._entry_price = pos.entry_price
            self._side = 1 if pos.side == Side.BUY else -1
            self._pos_5m_bars = 0
            self._idle_5m_bars = 0
            event = "open"
        elif was_in_pos and not now_in_pos:            # закрылись
            event = "close"
        elif now_in_pos:                               # держим позицию
            event = "hold_pos"
            if state.new_5m_closed:
                self._pos_5m_bars += 1
        else:                                          # флэт
            event = "hold_flat"
            if state.new_5m_closed:
                self._idle_5m_bars += 1

        uPNL = self._upnl(state)
        koeff = self._market_koeff(state)
        reward = self.reward(event, uPNL, koeff)

        self._in_position = now_in_pos
        if not now_in_pos:
            self._entry_price, self._side = None, 0

        obs = self._obs(features)
        terminated = self.env.done()                   # конец эпизода (исчерпан отрезок)
        truncated = False
        info = {"event": event, "intent": intent, "equity": state.equity,
                "uPNL": uPNL, "in_pos": now_in_pos, "koeff": round(koeff, 2),
                "pos_5m": self._pos_5m_bars, "idle_5m": self._idle_5m_bars,
                "action_mask": self.action_masks()}
        return obs, float(reward), terminated, truncated, info

    # --- хелперы ---

    def _orders_for(self, action, in_pos):
        """Действие -> список ордеров + intent (для отладки). Целевая-сторонняя модель.

        В позиции добор запрещён: тык в СВОЮ сторону = держать (no-op). Закрытие —
        только тык в противоположную сторону. Так удвоение невозможно структурно.
        """
        if not in_pos:
            if action == 1:
                return [self._market(Side.BUY)], "open_long"
            if action == 2:
                return [self._market(Side.SELL)], "open_short"
            return [], "hold"
        pos = self._last_state.positions[0]
        own = 1 if pos.side == Side.BUY else 2         # действие «в свою сторону»
        if action == 0 or action == own:
            return [], "hold"                          # держим (добор игнорируем)
        side = Side.SELL if pos.side == Side.BUY else Side.BUY
        return [self._market(side, qty=pos.qty, reduce_only=True,
                             target_position_id=pos.id)], "close"

    def _market(self, side, qty=None, reduce_only=False, target_position_id=None):
        self._oid += 1
        if qty is None:                                # вход: доля equity по текущей цене
            eq, px = self._last_state.equity, self._last_state.price
            qty = self.cfg.position_frac * eq / px if px > 0 else 0.0
        return Order(id=self._oid, side=side, price=0.0, qty=qty,
                     type=OrderType.MARKET, reduce_only=reduce_only,
                     target_position_id=target_position_id, tag="rl")

    def _upnl(self, state):
        """Нереализованная доходность (доля) от цены входа; np.exp(uPNL) ждёт долю."""
        if not self._entry_price:
            return 0.0
        return self._side * (state.price - self._entry_price) / self._entry_price

    def _obs(self, features):
        if features is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        return np.asarray(features, dtype=np.float32)
