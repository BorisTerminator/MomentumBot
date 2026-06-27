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
from engine.levels.indicators import atr
from engine.orders import Order, OrderType, Side


def convex_reward(r, lam_gain, lam_loss, lo, hi):
    """Выпуклая награда за R-мультипл: клампим R, затем r + lam·sign(r)·r².

    Выпуклость → крупная сделка ценнее нескольких мелких (анти-скальп). lam_loss>lam_gain
    → убыток штрафуется сильнее симметричной прибыли (loss aversion, «кнут»).
    """
    r = lo if r < lo else hi if r > hi else r
    lam = lam_gain if r >= 0 else lam_loss
    sign = 1.0 if r >= 0 else -1.0
    return r + lam * sign * r * r


@dataclass
class RewardConfig:
    """Награда = прирост капитала за шаг (Δequity, mark-to-market) + параметры эпизода.

    Награда буквально равна заработанным деньгам, поэтому читить нечем: держать
    убыток = отрицательная награда каждый шаг. «Сделки ради сделок» гасят ИЗДЕРЖКИ
    (задаются в `SimConfig`): каждый round-trip списывает комиссию → бессмысленная
    сделка убыточна. Подкупа за активность НЕТ: флэт честно даёт 0.
    """
    position_frac: float = 0.95     # доля equity на вход (MARKET)
    reward_scale: float = 100.0     # награда = scale * Δequity / стартовый капитал
                                    # (scale=100 → награда в % капитала; сумма = % доходности)
    # --- структура эпизода и риск (Шаг 6) ---
    per_trade_episode: bool = True  # эпизод = ОДНА сделка (терминал на закрытии позиции)
    stop_atr_mult: float = 1.5      # авто-стоп на N·ATR от входа (0 = без стопа)
    # --- форма награды: гибрид Δequity-shaping + выпуклая терминальная R-награда ---
    w_dense: float = 0.15       # вес плотного Δequity-shaping (шёпот внутри сделки)
    lam_gain: float = 0.5       # кривизна параболы для прибыли (конфетка)
    lam_loss: float = 0.7       # кривизна для убытка (кнут сильнее: loss aversion)
    r_clamp_lo: float = -2.0    # нижний кламп R (гэп за стоп)
    r_clamp_hi: float = 6.0     # верхний кламп R (ограничение дисперсии)
    trade_penalty: float = 0.0  # штраф за сделку (R-ед.): сделка в плюс лишь при f(R)>penalty
                                # синтетический «налог на сделку» (анти-скальп), не зависит от костов
    min_hold_bars: int = 0      # жёсткий min-hold: первые N баров после открытия «закрыть»
                                # ЗАПРЕЩЕНО маской (физический запрет скальпа; авто-стоп не задет)
    # --- штраф за возврат нереализованной прибыли от пика (учим фиксировать профит) ---
    giveback_penalty: float = 0.0   # коэф. штрафа за откат прибыли от пика (R-ед., 0 = выкл)
    giveback_deadband: float = 0.0  # не штрафуем мелкие откаты < deadband (в R)
    # --- ЭКСПЕРИМЕНТ (курсовая): явный линейный бонус за выход в профит ∝ R ---
    exit_bonus: float = 0.0     # доп. награда на закрытии = exit_bonus * max(0, R_clamped)
                                # (0 = выкл; гипотеза юзера «учим закрывать прибыль»)


class TradingEnv(gym.Env):
    """RL-обёртка (gym.Env) над движком `Environment`.

    Действие (Discrete 3) — целевая сторона:
      0 = ждать / держать
      1 = LONG-намерение   (флэт → открыть лонг; в лонге → держать; в шорте → закрыть)
      2 = SHORT-намерение  (флэт → открыть шорт; в шорте → держать; в лонге → закрыть)
    ДОБОР НЕВОЗМОЖЕН: тык в свою сторону в позиции = no-op (защита от удвоения).
    Бессмысленные действия прячутся маской `action_masks()` (для MaskablePPO).

    observation = вектор фич (он уже несёт состояние позиции: pos_side/pos_upnl/pos_bars).

    Эпизоды (Шаг 6): при `per_trade_episode` эпизод = ОДНА сделка (терминал на закрытии
    позиции — сам вышел ИЛИ выбило авто-стопом на `stop_atr_mult·ATR`). Прогрев дорогой,
    поэтому идём ЧАНКАМИ: случайный 2-дневный кусок прогревается один раз, а внутри каждая
    сделка = отдельный gym-эпизод (`reset` продолжает тот же чанк, пока он не исчерпан).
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
        self._start_capital = env.sim_config.starting_capital   # для нормировки награды
        self._oid = 0
        self._sequential = False                       # режим валидации (без per-trade)
        self._reset_episode_state()

    # --- внутреннее состояние эпизода ---

    def _reset_episode_state(self):
        self._last_state = None
        self._last_view = None
        self._last_features = None
        self._in_position = False
        self._entry_price = None
        self._side = 0              # +1 лонг, -1 шорт, 0 флэт
        self._prev_equity = None    # equity на прошлом шаге (для Δequity-награды)
        self._stop_oid = None       # id активного стоп-ордера (None = нет)
        self._stop_price = None
        self._risk_dollars = None   # риск сделки (1R в деньгах), захват на открытии
        self._steps_in_pos = 0      # баров в текущей позиции (для жёсткого min-hold)
        self._peak_R = 0.0          # пик нереализованной прибыли сделки (R), для giveback
        self._prev_dd = 0.0         # отданная от пика прибыль на прошлом шаге (R)

    # --- НАГРАДА = Δequity (прирост капитала за шаг, mark-to-market) ---

    def _reward(self, equity):
        """Награда = scale * (прирост капитала за шаг) / стартовый капитал.

        Косты уже внутри `equity` (комиссии списаны движком), поэтому бессмысленные
        сделки штрафуются автоматически. Сумма наград за эпизод телескопируется в
        итоговую доходность — максимизируя награду, агент максимизирует прибыль.
        """
        r = self.cfg.reward_scale * (equity - self._prev_equity) / self._start_capital
        self._prev_equity = equity
        return r

    def _terminal_reward(self):
        """Выпуклая награда за R-мультипл закрытой сделки. Возвращает (reward, R).

        R = net_realized_pnl / risk; net = gross pnl − комиссии; risk захвачен на открытии.
        """
        trade = self.env._sim.trades[-1]
        net = trade.pnl - trade.fees
        risk = self._risk_dollars
        if not risk or risk <= 0:
            return 0.0, 0.0
        R = net / risk
        R_clamped = max(self.cfg.r_clamp_lo, min(self.cfg.r_clamp_hi, R))
        shaped = convex_reward(R, self.cfg.lam_gain, self.cfg.lam_loss,
                               self.cfg.r_clamp_lo, self.cfg.r_clamp_hi)
        shaped -= self.cfg.trade_penalty           # «налог на сделку»: мелкие сделки в минус
        shaped += self.cfg.exit_bonus * max(0.0, R_clamped)   # ЭКСПЕРИМЕНТ: бонус за профитный выход
        return self.cfg.reward_scale * shaped, R_clamped

    def _giveback_reward(self, cur_R):
        """Штраф (в R, >=0) за откат нереализованной прибыли от ПИКА на ТЕКУЩЕМ шаге.

        Учит фиксировать профит: дошёл до большого плюса — не отдавай. Платится ПОБАРНО
        (не на закрытии), поэтому не съедается дисконтом на длинных холдах. Штрафуется
        только ОТДАННАЯ прибыль (от пика к нулю); чистый убыток не трогаем — это дело стопа.
        """
        if cur_R > self._peak_R:
            self._peak_R = cur_R
        given_back = self._peak_R - max(cur_R, 0.0)          # сколько прибыли отдали (0..peak)
        eff = max(0.0, given_back - self.cfg.giveback_deadband)
        delta = max(0.0, eff - self._prev_dd)                # прирост отката за этот шаг
        self._prev_dd = eff
        return delta

    # --- маска допустимых действий (для action masking / MaskablePPO) ---

    def action_masks(self):
        """Булева маска [wait, long, short] для ТЕКУЩЕГО состояния.
        Прячет добор в свою сторону (он всё равно no-op), оставляя осмысленные ходы."""
        if not self._in_position:
            return np.array([True, True, True])      # флэт: жди / открой лонг / открой шорт
        if self.cfg.min_hold_bars and self._steps_in_pos < self.cfg.min_hold_bars:
            return np.array([True, False, False])    # min-hold: закрытие запрещено, только держать
        if self._side > 0:                           # в лонге: 1 — добор (прячем); 2 — закрыть
            return np.array([True, False, True])
        return np.array([True, True, False])         # в шорте: 2 — добор (прячем); 1 — закрыть

    # --- gym API ---

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._sequential = bool(options and options.get("mode") == "sequential")

        if self._sequential:
            # детерминированный прогон по всему ряду (валидация/оценка)
            state, view, features = self.env.reset_sequential()
        elif (self.cfg.per_trade_episode and self._last_features is not None
              and not self._in_position and not self.env.done()):
            # ПРОДОЛЖАЕМ текущий чанк: новая эпизод-сделка с того же места, без прогрева
            state, view, features = self._last_state, self._last_view, self._last_features
        else:
            # новый случайный чанк (прогрев один раз на чанк)
            rng = random.Random(int(self.np_random.integers(2**31)))
            state, view, features = self.env.reset_episode(rng)

        self._reset_episode_state()
        self._last_state, self._last_view, self._last_features = state, view, features
        self._in_position = bool(state.positions) if state else False
        self._prev_equity = state.equity if state else self._start_capital
        return self._obs(features), {}

    def step(self, action):
        was_in_pos = self._in_position

        orders, intent = self._orders_for(int(action), was_in_pos)
        self.env.submit(orders)
        state, view, features = self.env.step()        # ордера наливаются здесь (next bar)
        self._last_state, self._last_view, self._last_features = state, view, features
        now_in_pos = bool(state.positions)

        exit_reason = None
        if not was_in_pos and now_in_pos:              # открылись
            pos = state.positions[0]
            self._entry_price = pos.entry_price
            self._side = 1 if pos.side == Side.BUY else -1
            self._place_stop(state)                    # авто-стоп на N·ATR от входа
            if self._stop_price is not None:           # 1R = дистанция до стопа в деньгах
                self._risk_dollars = abs(self._entry_price - self._stop_price) * pos.qty
            else:                                      # стопа нет → fallback 1·ATR
                a = atr(state.closed_5m, self.env.feature_config.atr_period)
                self._risk_dollars = a * pos.qty
            self._peak_R, self._prev_dd = 0.0, 0.0     # новая сделка → сброс пика прибыли
            event = "open"
        elif was_in_pos and not now_in_pos:            # закрылись (сам или стопом)
            event = "close"
            exit_reason = "stop" if any(f.tag == "stop" for f in state.fills) else "agent"
            self._cancel_stop()                        # снять стоп, если выходил сам
        elif now_in_pos:                               # держим позицию
            event = "hold_pos"
        else:                                          # флэт
            event = "hold_flat"

        uPNL = self._upnl(state)
        reward = self.cfg.w_dense * self._reward(state.equity)   # плотный shaping (шёпот)
        R_info = None
        if event == "close":                                     # выпуклая R-награда (громко)
            r_term, R_info = self._terminal_reward()
            reward += r_term
        elif (self.cfg.giveback_penalty > 0 and now_in_pos       # штраф за откат прибыли от пика
              and self._risk_dollars):
            qty = state.positions[0].qty
            cur_R = self._side * (state.price - self._entry_price) * qty / self._risk_dollars
            reward -= self.cfg.reward_scale * self.cfg.giveback_penalty * self._giveback_reward(cur_R)

        self._in_position = now_in_pos
        self._steps_in_pos = self._steps_in_pos + 1 if now_in_pos else 0   # для min-hold
        if not now_in_pos:
            self._entry_price, self._side = None, 0

        obs = self._obs(features)
        # терминал: исчерпан чанк/данные ИЛИ (per-trade) закрылась позиция вне eval
        terminated = self.env.done() or (
            self.cfg.per_trade_episode and not self._sequential and event == "close")
        truncated = False
        info = {"event": event, "intent": intent, "equity": state.equity,
                "uPNL": uPNL, "in_pos": now_in_pos, "exit_reason": exit_reason,
                "n_trades": len(self.env._sim.trades),  # завершённых сделок за чанк
                "R": R_info,                            # R-мультипл закрытой сделки (или None)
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

    # --- авто-стоп по ATR ---

    def _place_stop(self, state):
        """Поставить защитный стоп на `stop_atr_mult·ATR` от входа (reduce-only STOP)."""
        if self.cfg.stop_atr_mult <= 0:
            return
        a = atr(state.closed_5m, self.env.feature_config.atr_period)
        if a <= 0:
            return
        pos = state.positions[0]
        dist = self.cfg.stop_atr_mult * a
        if self._side > 0:                             # лонг → стоп ниже, sell
            self._stop_price = self._entry_price - dist
            side = Side.SELL
        else:                                          # шорт → стоп выше, buy
            self._stop_price = self._entry_price + dist
            side = Side.BUY
        self._oid += 1
        self._stop_oid = self._oid
        self.env.submit([Order(id=self._oid, side=side, price=self._stop_price,
                               qty=pos.qty, type=OrderType.STOP, reduce_only=True,
                               target_position_id=pos.id, tag="stop")])

    def _cancel_stop(self):
        """Снять активный стоп (при выходе агентом; после срабатывания — no-op)."""
        if self._stop_oid is not None:
            self.env.cancel(self._stop_oid)
        self._stop_oid = None
        self._stop_price = None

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
