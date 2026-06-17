# RL Reward Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Заменить плоскую Δequity-награду на гибрид (плотный Δequity-shaping + выпуклая
терминальная R-награда за реализованный результат сделки) и поднять γ, чтобы агент перестал
скальпить и научился торговать от уровней.

**Architecture:** Вся форма награды живёт в `engine/rl/trading_env.py` (`RewardConfig` +
`TradingEnv`). Добавляем чистую функцию `convex_reward(R, …)` (тестируется изолированно),
захват риска сделки на открытии (`risk = |entry − stop|·qty`), расчёт R-мультипла на
закрытии и гибридную сборку награды в `step()`. Гиперпараметры обучения (γ, косты, новые
поля `RewardConfig`) и диагностику правим в `train_rl.ipynb`.

**Tech Stack:** Python 3.12, gymnasium, sb3-contrib (MaskablePPO), pytest. Windows.

## Global Constraints

- Награда буквально = деньги/R; per-step часть телескопируется, терминальная платится ОДИН раз
  на баре закрытия (`event == "close"`), и НИКОГДА во флэте/удержании.
- `net_realized_pnl = Trade.pnl − Trade.fees` (gross pnl минус комиссии).
- Риск сделки (1R) = `|entry_price − stop_price| · qty_entry`; если стопа нет
  (`stop_atr_mult == 0`) → fallback `risk = 1.0 · ATR_entry · qty_entry`.
- Дефолты новых полей: `w_dense=0.15`, `lam_gain=0.5`, `lam_loss=0.7`, `r_clamp_lo=-2.0`,
  `r_clamp_hi=6.0`.
- `f(R) = R + (lam_gain if R≥0 else lam_loss) · sign(R) · R²`, R предварительно клампится в
  `[r_clamp_lo, r_clamp_hi]`.
- Косты при обучении И валидации одинаковые (~0.05% round-trip). Фичи и action space НЕ трогаем.
- TDD: тест → красный → минимальная реализация → зелёный → коммит. Запуск: `pytest -q`.

---

### Task 1: `RewardConfig` поля + чистая функция `convex_reward`

**Files:**
- Modify: `engine/rl/trading_env.py` (dataclass `RewardConfig` ~строки 20-34; добавить
  module-level `convex_reward` рядом с импортами)
- Test: `tests/test_trading_env.py`

**Interfaces:**
- Produces: `convex_reward(r: float, lam_gain: float, lam_loss: float, lo: float, hi: float) -> float`
  — клампит `r` в `[lo, hi]`, затем возвращает `r + lam·sign(r)·r²` (lam=lam_gain при r≥0,
  иначе lam_loss).
- Produces: новые поля `RewardConfig`: `w_dense`, `lam_gain`, `lam_loss`, `r_clamp_lo`, `r_clamp_hi`.

- [ ] **Step 1: Написать падающие тесты**

В конец `tests/test_trading_env.py` добавить:

```python
from engine.rl.trading_env import convex_reward


def test_convex_reward_is_convex_on_gains():
    # f(2) должно быть БОЛЬШЕ, чем 2*f(1): крупная сделка ценнее двух мелких
    f1 = convex_reward(1.0, 0.5, 0.7, -2.0, 6.0)
    f2 = convex_reward(2.0, 0.5, 0.7, -2.0, 6.0)
    assert f1 == 1.5                 # 1 + 0.5*1*1
    assert f2 == 4.0                 # 2 + 0.5*1*4
    assert f2 > 2 * f1               # выпуклость


def test_convex_reward_loss_aversion():
    # убыток амплифицируется сильнее симметричной прибыли (lam_loss > lam_gain)
    gain = convex_reward(1.0, 0.5, 0.7, -2.0, 6.0)
    loss = convex_reward(-1.0, 0.5, 0.7, -2.0, 6.0)
    assert loss == -1.7              # -1 + 0.7*(-1)*1
    assert abs(loss) > gain


def test_convex_reward_clamps_R():
    # R за пределами клампа обрезается до границ ДО возведения в квадрат
    assert convex_reward(10.0, 0.5, 0.7, -2.0, 6.0) == convex_reward(6.0, 0.5, 0.7, -2.0, 6.0)
    assert convex_reward(-5.0, 0.5, 0.7, -2.0, 6.0) == convex_reward(-2.0, 0.5, 0.7, -2.0, 6.0)


def test_reward_config_has_new_fields():
    cfg = RewardConfig()
    assert cfg.w_dense == 0.15
    assert cfg.lam_gain == 0.5
    assert cfg.lam_loss == 0.7
    assert cfg.r_clamp_lo == -2.0
    assert cfg.r_clamp_hi == 6.0
```

- [ ] **Step 2: Запустить — убедиться, что падает**

Run: `pytest tests/test_trading_env.py -k "convex_reward or new_fields" -q`
Expected: FAIL (`ImportError: cannot import name 'convex_reward'`).

- [ ] **Step 3: Реализовать функцию и поля**

В `engine/rl/trading_env.py` сразу после импортов (после строки `from engine.orders import …`)
добавить:

```python
def convex_reward(r, lam_gain, lam_loss, lo, hi):
    """Выпуклая награда за R-мультипл: клампим R, затем r + lam·sign(r)·r².

    Выпуклость → крупная сделка ценнее нескольких мелких (анти-скальп). lam_loss>lam_gain
    → убыток штрафуется сильнее симметричной прибыли (loss aversion, «кнут»).
    """
    r = lo if r < lo else hi if r > hi else r
    lam = lam_gain if r >= 0 else lam_loss
    sign = 1.0 if r >= 0 else -1.0
    return r + lam * sign * r * r
```

В dataclass `RewardConfig` (после поля `stop_atr_mult`) добавить:

```python
    # --- форма награды: гибрид Δequity-shaping + выпуклая терминальная R-награда ---
    w_dense: float = 0.15       # вес плотного Δequity-shaping (шёпот внутри сделки)
    lam_gain: float = 0.5       # кривизна параболы для прибыли (конфетка)
    lam_loss: float = 0.7       # кривизна для убытка (кнут сильнее: loss aversion)
    r_clamp_lo: float = -2.0    # нижний кламп R (гэп за стоп)
    r_clamp_hi: float = 6.0     # верхний кламп R (ограничение дисперсии)
```

- [ ] **Step 4: Запустить — убедиться, что зелёно**

Run: `pytest tests/test_trading_env.py -k "convex_reward or new_fields" -q`
Expected: PASS (4 теста).

- [ ] **Step 5: Коммит**

```bash
git add engine/rl/trading_env.py tests/test_trading_env.py
git commit -m "feat(rl): convex_reward + RewardConfig поля для гибридной награды

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: Захват риска на открытии + терминальная R-награда в `step()`

**Files:**
- Modify: `engine/rl/trading_env.py` (`_reset_episode_state`, `step`, новый `_terminal_reward`)
- Test: `tests/test_trading_env.py`

**Interfaces:**
- Consumes: `convex_reward(...)`, поля `RewardConfig` (Task 1).
- Produces: `info["R"]` — клампленный R закрытой сделки на баре `event=="close"`, иначе `None`.
- Produces: `self._risk_dollars` — риск (1R в деньгах), захваченный на открытии.
- Поведение награды: `reward = w_dense·(reward_scale·Δeq/cap)`; на закрытии
  `+= reward_scale·convex_reward(net_pnl/risk, …)`.

- [ ] **Step 1: Написать падающие тесты**

В конец `tests/test_trading_env.py` добавить:

```python
def test_risk_captured_from_stop_on_open():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=1.5))
    tenv.reset(seed=0)
    tenv.step(1)                                 # открыли лонг
    pos = tenv._last_state.positions[0]
    expected = abs(tenv._entry_price - tenv._stop_price) * pos.qty
    assert tenv._risk_dollars == expected
    assert tenv._risk_dollars > 0


def test_terminal_reward_paid_once_on_close():
    # на открытии/удержании reward_close не платится; на закрытии — выпуклая R-награда
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=1.5, w_dense=0.0))
    tenv.reset(seed=0)
    _, r_open, _, _, i_open = tenv.step(1)       # открыли (w_dense=0 → dense=0)
    assert i_open["R"] is None
    assert r_open == 0.0
    _, r_close, _, _, i_close = tenv.step(2)     # закрыли
    assert i_close["event"] == "close"
    assert i_close["R"] is not None
    # награда закрытия = reward_scale * convex_reward(R)
    R = i_close["R"]
    expected = tenv.cfg.reward_scale * convex_reward(
        R, tenv.cfg.lam_gain, tenv.cfg.lam_loss, tenv.cfg.r_clamp_lo, tenv.cfg.r_clamp_hi)
    assert abs(r_close - expected) < 1e-6


def test_hybrid_step_has_dense_plus_terminal():
    # на НЕ-закрывающем шаге награда = только dense-часть (w_dense * scaled Δequity)
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=0, w_dense=0.15))
    tenv.reset(seed=0)
    tenv.step(1)                                 # открыли
    prev_eq = tenv._prev_equity
    _, r_hold, _, _, i_hold = tenv.step(1)       # держим (добор no-op)
    assert i_hold["event"] == "hold_pos"
    assert i_hold["R"] is None
    expected = 0.15 * 100.0 * (i_hold["equity"] - prev_eq) / tenv._start_capital
    assert abs(r_hold - expected) < 1e-6


def test_risk_fallback_without_stop():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=0))
    tenv.reset(seed=0)
    tenv.step(1)                                 # открыли без стопа
    assert tenv._stop_price is None
    assert tenv._risk_dollars > 0                # fallback по ATR сработал
```

- [ ] **Step 2: Запустить — убедиться, что падает**

Run: `pytest tests/test_trading_env.py -k "risk or terminal or hybrid" -q`
Expected: FAIL (`AttributeError: '_risk_dollars'` / `KeyError: 'R'`).

- [ ] **Step 3: Реализовать**

(3a) В `_reset_episode_state` (после `self._stop_price = None`) добавить:

```python
        self._risk_dollars = None   # риск сделки (1R в деньгах), захват на открытии
```

(3b) Добавить метод `_terminal_reward` (рядом с `_reward`):

```python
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
        shaped = convex_reward(R, self.cfg.lam_gain, self.cfg.lam_loss,
                               self.cfg.r_clamp_lo, self.cfg.r_clamp_hi)
        R_clamped = max(self.cfg.r_clamp_lo, min(self.cfg.r_clamp_hi, R))
        return self.cfg.reward_scale * shaped, R_clamped
```

(3c) В `step`, в ветке открытия (`if not was_in_pos and now_in_pos:`), после
`self._place_stop(state)` добавить захват риска:

```python
            pos_qty = pos.qty
            if self._stop_price is not None:
                self._risk_dollars = abs(self._entry_price - self._stop_price) * pos_qty
            else:                                  # стопа нет → fallback 1·ATR
                a = atr(state.closed_5m, self.env.feature_config.atr_period)
                self._risk_dollars = a * pos_qty
```

(3d) В `step` заменить блок расчёта награды. Было:

```python
        uPNL = self._upnl(state)
        reward = self._reward(state.equity)            # = Δequity (mark-to-market)
```

Стало:

```python
        uPNL = self._upnl(state)
        reward = self.cfg.w_dense * self._reward(state.equity)   # плотный shaping (шёпот)
        R_info = None
        if event == "close":                                     # выпуклая R-награда (громко)
            r_term, R_info = self._terminal_reward()
            reward += r_term
```

(3e) В `step` в словарь `info` добавить ключ `"R"`. В существующем `info = {…}` добавить:

```python
                "R": R_info,
```

- [ ] **Step 4: Запустить — убедиться, что зелёно (и старые тесты живы)**

Run: `pytest tests/test_trading_env.py -q`
Expected: PASS (все тесты, включая старые `test_flat_step_reward_is_zero`,
`test_reward_is_scaled_equity_delta`, `test_per_trade_episode_terminates_on_close`).

- [ ] **Step 5: Коммит**

```bash
git add engine/rl/trading_env.py tests/test_trading_env.py
git commit -m "feat(rl): захват риска на открытии + терминальная выпуклая R-награда

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Гиперпараметры обучения (γ) + диагностика R в `train_rl.ipynb`

**Files:**
- Modify: `train_rl.ipynb` (CELL 3 `reward_cfg`; CELL 8 `gamma`; CELL 10 `TradeStats`)

**Interfaces:**
- Consumes: `info["R"]` (Task 2), новые поля `RewardConfig` (Task 1).

> Примечание: ноутбук вне git и не покрыт pytest — правки конфигурационные, проверяются
> smoke-прогоном. Используйте NotebookEdit для правки ячеек.

- [ ] **Step 1: Поднять γ (CELL 8)**

В ячейке создания `MaskablePPO` заменить `gamma=0.99` → `gamma=0.999`. Рядом обновить
комментарий: `# γ=0.999 — полураспад ~11.5ч, агент может ждать уровень часами`.

- [ ] **Step 2: Включить новые поля награды (CELL 3)**

Заменить создание `reward_cfg` на:

```python
# Гибридная награда: плотный Δequity-shaping + выпуклая терминальная R-награда.
reward_cfg = RewardConfig(reward_scale=100.0,
                          per_trade_episode=True,
                          stop_atr_mult=2.5,
                          w_dense=0.15,        # шёпот внутри сделки
                          lam_gain=0.5,        # конфетка за крупную прибыль
                          lam_loss=0.7)        # кнут за убыток (loss aversion)
```

Косты в `sim_cfg` оставить как есть (~0.05% round-trip — обучение И валидация одинаково).

- [ ] **Step 3: Диагностика R-распределения (CELL 10, `TradeStats`)**

Заменить тело `TradeStats._on_step` на (логируем R-медиану и скальп-долю поверх старых метрик):

```python
    def __init__(self):
        super().__init__()
        self._abs_R = []          # |R| завершённых сделок (для медианы и скальп-доли)

    def _on_step(self):
        for info in self.locals["infos"]:
            R = info.get("R")
            if R is not None:
                self._abs_R.append(abs(R))
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.logger.record_mean("custom/trades_per_ep", info.get("n_trades", 0))
                self.logger.record_mean("custom/equity_end", info.get("equity", 0.0))
                if self._abs_R:
                    arr = np.array(self._abs_R)
                    self.logger.record("custom/abs_R_median", float(np.median(arr)))
                    self.logger.record("custom/scalp_share", float((arr < 0.3).mean()))
                    self._abs_R = []
        return True
```

(`np` уже импортирован в CELL 1; `__init__` добавляется в класс `TradeStats`.)

- [ ] **Step 4: Smoke-прогон**

Перезапустить ядро ноутбука, выполнить ячейки до `model.learn` с маленьким
`TOTAL_TIMESTEPS` (напр. 20_000). Убедиться: обучение стартует без ошибок, в TB появляются
`custom/abs_R_median` и `custom/scalp_share`, `trades_per_ep` логируется.
Expected: нет исключений; новые скаляры видны в TB.

- [ ] **Step 5: Коммит (только если ноутбук трекается; иначе пропустить)**

```bash
git add train_rl.ipynb 2>/dev/null && git commit -m "feat(rl): γ=0.999 + гибридная награда + диагностика R в train_rl

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>" || echo "ноутбук вне git — коммит пропущен"
```

---

## Self-Review

**Spec coverage:**
- Секция 1 (γ→0.999, косты 0.05%, per-trade, фичи не трогаем) → Task 3 (γ, косты),
  остальное = без изменений (подтверждено).
- Секция 2 (гибрид: dense·w_dense + терминальная f(R), R=net/risk, клампы, lam-асимметрия)
  → Task 1 (`convex_reward`, поля) + Task 2 (риск, терминал, сборка в step).
- Секция 3 (вне скоупа) → ничего не делаем (нет задач — корректно).
- Секция 4 (диагностика: trades_per_ep, equity_end, R-распределение, скальп-доля) → Task 3 Step 3.
- Секция 5 (тесты f(R), R-расчёт, разовость, флэт=0, гибрид) → Task 1 + Task 2 тесты.

**Placeholder scan:** плейсхолдеров нет; весь код приведён целиком.

**Type consistency:** `convex_reward(r, lam_gain, lam_loss, lo, hi)` — единая сигнатура в
Task 1/2/тестах. `_terminal_reward()` возвращает `(reward, R)`. `info["R"]` —
клампленный R или None. `self._risk_dollars` — единое имя в Task 2.
```
