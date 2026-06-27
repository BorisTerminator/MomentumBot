# Risk Machine (Trend) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Обернуть готовую трендовую корзину в портфельный риск-слой (vol-target + circuit-breaker просадки + кап гросса) и доказать на OOS, что просадку держим у ~10%, не теряя доходность.

**Architecture:** Риск-слой как пост-процессор над альфой: Donchian-сигнал даёт направление, per-symbol vol-target — размер, портфельный слой масштабирует суммарную экспозицию множителями s_vol·s_dd и капами. Всё в одном лёгком причинном pandas-бэктестере `examples/risk_machine.py`; чистые риск-примитивы — отдельные тестируемые функции.

**Tech Stack:** Python 3.12, numpy, pandas, pytest. Переиспуем `examples/trend_basket.py` (load, atr_array, косты) и `instruments/universe.json`.

## Global Constraints

- **Коммиты отложены по просьбе юзера** — работаем в рабочем дереве, ничего не коммитим. Шаги «коммит» заменены на «прогнать тесты, убедиться что зелёные».
- **Запуск только через `-m`** (пакет `examples` затеняется site-packages): `python -m examples.risk_machine`, тесты `python -m pytest`.
- **Причинность (no-lookahead) обязательна**: любые окна/каналы/волатильность — строго по барам < t (через `.shift(1)`/прошлые срезы). Каждый сигнальный/риск-блок имеет тест сдвига.
- **Реальные косты**: `FEE=0.00055` (taker) + `SLIP=0.0005`, списываются с дельты позиции в ноционале.
- **Дефолты риск-слоя (от первого принципа, НЕ из OOS):** target_vol=0.15 (год.), dd_soft=0.06, dd_hard=0.10, per_symbol_frac=0.20 (доля гросса), gross_frac=1.5 (доля equity), risk_frac=0.01, atr_period=48, BARS_PER_YEAR=105_120 (5m).

---

### Task 1: Scaffold + Donchian-сигнал (чистое направление)

**Files:**
- Create: `examples/risk_machine.py`
- Test: `tests/test_risk_machine.py`

**Interfaces:**
- Consumes: `examples.trend_basket.load`, `examples.trend_basket.atr_array`, `FEE`, `SLIP`.
- Produces: `donchian_signal(h, l, c, entry_n, exit_n, allow_short) -> np.ndarray` (направление −1/0/+1 на бар, причинно).

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_risk_machine.py
import numpy as np
from examples.risk_machine import donchian_signal


def test_donchian_signal_breakout_and_causal():
    # цена пробивает вверх канал -> сигнал +1, затем держится
    c = np.concatenate([np.full(60, 100.0), np.linspace(101, 130, 60)])
    h = c + 0.5
    l = c - 0.5
    d = donchian_signal(h, l, c, entry_n=20, exit_n=10, allow_short=False)
    assert d.shape == c.shape
    assert set(np.unique(d)).issubset({-1.0, 0.0, 1.0})
    assert d[-1] == 1.0                      # в восходящем пробое держим лонг
    assert d[:21].sum() == 0.0               # на прогреве позиции нет

    # no-lookahead: будущие бары не меняют прошлое направление
    d_short = donchian_signal(h[:90], l[:90], c[:90], 20, 10, False)
    assert np.array_equal(d[:90], d_short)
```

- [ ] **Step 2: Запустить — убедиться что падает**

Run: `python -m pytest tests/test_risk_machine.py::test_donchian_signal_breakout_and_causal -v`
Expected: FAIL (`ModuleNotFoundError` / `ImportError: cannot import name 'donchian_signal'`).

- [ ] **Step 3: Реализовать модуль и функцию**

```python
# examples/risk_machine.py
"""risk_machine — портфельный риск-слой над трендовой корзиной (под-проект №1).

Альфа (Donchian) даёт направление, per-symbol vol-target — размер, портфельный слой
масштабирует суммарную экспозицию (vol-target + circuit-breaker просадки + кап гросса),
держа просадку у ~10%. Причинный pandas-бэктестер, реальные косты.
См. docs/superpowers/specs/2026-06-24-risk-machine-trend-design.md.

Запуск: python -m examples.risk_machine
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

from examples.trend_basket import load, atr_array, FEE, SLIP

BARS_PER_YEAR = 105_120          # 5m баров в году


def donchian_signal(h, l, c, entry_n, exit_n, allow_short):
    """Желаемое направление −1/0/+1 на каждом баре. Каналы по барам < t (shift(1))."""
    n = len(c)
    hi_e = pd.Series(h).shift(1).rolling(entry_n, min_periods=entry_n).max().to_numpy()
    lo_e = pd.Series(l).shift(1).rolling(entry_n, min_periods=entry_n).min().to_numpy()
    hi_x = pd.Series(h).shift(1).rolling(exit_n, min_periods=exit_n).max().to_numpy()
    lo_x = pd.Series(l).shift(1).rolling(exit_n, min_periods=exit_n).min().to_numpy()
    dirn = np.zeros(n)
    pos = 0
    warm = max(entry_n, exit_n) + 1
    for t in range(warm, n):
        if pos == 0:
            if c[t] > hi_e[t]:
                pos = 1
            elif allow_short and c[t] < lo_e[t]:
                pos = -1
        elif pos > 0:
            if c[t] < lo_x[t]:
                pos = -1 if (allow_short and c[t] < lo_e[t]) else 0
        else:
            if c[t] > hi_x[t]:
                pos = 1 if c[t] > hi_e[t] else 0
        dirn[t] = pos
    return dirn
```

- [ ] **Step 4: Запустить — убедиться что проходит**

Run: `python -m pytest tests/test_risk_machine.py::test_donchian_signal_breakout_and_causal -v`
Expected: PASS.

- [ ] **Step 5: Проверка (коммит отложен)**

Run: `python -m pytest tests/test_risk_machine.py -q` — все зелёные. НЕ коммитим.

---

### Task 2: circuit_breaker (множитель по просадке)

**Files:**
- Modify: `examples/risk_machine.py` (добавить функцию)
- Test: `tests/test_risk_machine.py` (добавить тест)

**Interfaces:**
- Produces: `circuit_breaker(dd, dd_soft=0.06, dd_hard=0.10) -> float` (1.0 при dd≤soft, 0.0 при dd≥hard, линейно между; dd≥0).

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_risk_machine.py  (добавить)
from examples.risk_machine import circuit_breaker


def test_circuit_breaker_shape():
    assert circuit_breaker(0.0) == 1.0
    assert circuit_breaker(0.06) == 1.0
    assert circuit_breaker(0.10) == 0.0
    assert circuit_breaker(0.15) == 0.0
    assert abs(circuit_breaker(0.08) - 0.5) < 1e-9      # середина
    # монотонно не возрастает
    xs = np.linspace(0, 0.12, 50)
    ys = np.array([circuit_breaker(x) for x in xs])
    assert np.all(np.diff(ys) <= 1e-12)
```

- [ ] **Step 2: Запустить — убедиться что падает**

Run: `python -m pytest tests/test_risk_machine.py::test_circuit_breaker_shape -v`
Expected: FAIL (`cannot import name 'circuit_breaker'`).

- [ ] **Step 3: Реализовать**

```python
# examples/risk_machine.py  (добавить после donchian_signal)
def circuit_breaker(dd, dd_soft=0.06, dd_hard=0.10):
    """dd≥0 — текущая просадка (доля от пика). Мягкий брейкер: 1.0 до soft, 0.0 на hard."""
    if dd <= dd_soft:
        return 1.0
    if dd >= dd_hard:
        return 0.0
    return (dd_hard - dd) / (dd_hard - dd_soft)
```

- [ ] **Step 4: Запустить — убедиться что проходит**

Run: `python -m pytest tests/test_risk_machine.py::test_circuit_breaker_shape -v`
Expected: PASS.

- [ ] **Step 5: Проверка (коммит отложен)**

Run: `python -m pytest tests/test_risk_machine.py -q` — зелёные. НЕ коммитим.

---

### Task 3: vol_target_scalar (множитель под целевую волатильность)

**Files:**
- Modify: `examples/risk_machine.py`
- Test: `tests/test_risk_machine.py`

**Interfaces:**
- Produces: `vol_target_scalar(realized_vol, target_vol, clamp=3.0) -> float`.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_risk_machine.py  (добавить)
from examples.risk_machine import vol_target_scalar


def test_vol_target_scalar():
    assert vol_target_scalar(0.0, 0.15) == 3.0           # нет волы -> кламп сверху
    assert abs(vol_target_scalar(0.15, 0.15) - 1.0) < 1e-9
    assert abs(vol_target_scalar(0.30, 0.15) - 0.5) < 1e-9
    assert vol_target_scalar(0.001, 0.15) == 3.0         # огромный множитель -> кламп
    assert vol_target_scalar(0.15, 0.15, clamp=0.5) == 0.5
```

- [ ] **Step 2: Запустить — убедиться что падает**

Run: `python -m pytest tests/test_risk_machine.py::test_vol_target_scalar -v`
Expected: FAIL.

- [ ] **Step 3: Реализовать**

```python
# examples/risk_machine.py  (добавить)
def vol_target_scalar(realized_vol, target_vol, clamp=3.0):
    """Скаляр гросса под целевую волу. realized_vol≤0 -> кламп сверху (без деления на ноль)."""
    if realized_vol <= 0:
        return clamp
    return min(clamp, target_vol / realized_vol)
```

- [ ] **Step 4: Запустить — убедиться что проходит**

Run: `python -m pytest tests/test_risk_machine.py::test_vol_target_scalar -v`
Expected: PASS.

- [ ] **Step 5: Проверка (коммит отложен)**

Run: `python -m pytest tests/test_risk_machine.py -q` — зелёные. НЕ коммитим.

---

### Task 4: apply_caps (кап на символ + общий гросс)

**Files:**
- Modify: `examples/risk_machine.py`
- Test: `tests/test_risk_machine.py`

**Interfaces:**
- Produces: `apply_caps(notional, equity, per_symbol_frac=0.20, gross_frac=1.5) -> np.ndarray` (вход/выход — подписанные ноционалы по символам).

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_risk_machine.py  (добавить)
from examples.risk_machine import apply_caps


def test_apply_caps_per_symbol_and_gross():
    # один символ доминирует -> кап на символ срежет его до 20% гросса
    capped = apply_caps(np.array([900.0, 50.0, 50.0]), equity=1000.0,
                        per_symbol_frac=0.20, gross_frac=10.0)
    gross = np.abs(capped).sum()
    assert np.abs(capped).max() <= 0.20 * gross + 1e-6

    # общий гросс > лимита -> ужать к gross_frac*equity
    capped2 = apply_caps(np.array([1000.0, -1000.0, 1000.0]), equity=1000.0,
                         per_symbol_frac=1.0, gross_frac=1.5)
    assert np.abs(capped2).sum() <= 1.5 * 1000.0 + 1e-6

    # в пределах лимитов — без изменений
    x = np.array([100.0, -100.0])
    assert np.allclose(apply_caps(x, 1000.0, 1.0, 1.5), x)
```

- [ ] **Step 2: Запустить — убедиться что падает**

Run: `python -m pytest tests/test_risk_machine.py::test_apply_caps_per_symbol_and_gross -v`
Expected: FAIL.

- [ ] **Step 3: Реализовать**

```python
# examples/risk_machine.py  (добавить)
def apply_caps(notional, equity, per_symbol_frac=0.20, gross_frac=1.5):
    """Кап на символ (доля гросса) затем общий гросс (доля equity). Подписанные ноционалы."""
    x = np.asarray(notional, dtype=float).copy()
    gross = np.abs(x).sum()
    if gross > 0:
        cap_sym = per_symbol_frac * gross
        x = np.clip(x, -cap_sym, cap_sym)
    gross = np.abs(x).sum()
    limit = gross_frac * equity
    if gross > limit and gross > 0:
        x *= limit / gross
    return x
```

- [ ] **Step 4: Запустить — убедиться что проходит**

Run: `python -m pytest tests/test_risk_machine.py::test_apply_caps_per_symbol_and_gross -v`
Expected: PASS.

- [ ] **Step 5: Проверка (коммит отложен)**

Run: `python -m pytest tests/test_risk_machine.py -q` — зелёные. НЕ коммитим.

---

### Task 5: metrics (maxDD, Calmar, Sharpe, CAGR)

**Files:**
- Modify: `examples/risk_machine.py`
- Test: `tests/test_risk_machine.py`

**Interfaces:**
- Produces: `metrics(eq, rets, periods_per_year=BARS_PER_YEAR) -> dict` с ключами `total, maxdd, sharpe, cagr, calmar`.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_risk_machine.py  (добавить)
from examples.risk_machine import metrics


def test_metrics_maxdd_and_calmar():
    eq = np.array([100.0, 110.0, 99.0, 120.0])           # пик 110 -> 99 = просадка -10%
    rets = np.diff(eq) / eq[:-1]
    m = metrics(eq, rets, periods_per_year=4)
    assert abs(m["maxdd"] - (-0.10)) < 1e-9
    assert m["total"] > 0
    assert m["calmar"] > 0                               # положит. доход / просадка
    # без просадки calmar = 0 (по соглашению), maxdd ~ 0
    eq2 = np.array([100.0, 101.0, 102.0])
    m2 = metrics(eq2, np.diff(eq2) / eq2[:-1], periods_per_year=4)
    assert m2["maxdd"] >= -1e-12 and m2["calmar"] == 0.0
```

- [ ] **Step 2: Запустить — убедиться что падает**

Run: `python -m pytest tests/test_risk_machine.py::test_metrics_maxdd_and_calmar -v`
Expected: FAIL.

- [ ] **Step 3: Реализовать**

```python
# examples/risk_machine.py  (добавить)
def metrics(eq, rets, periods_per_year=BARS_PER_YEAR):
    """Сводка по equity-кривой: доходность, maxDD, Sharpe, CAGR, Calmar."""
    eq = np.asarray(eq, dtype=float)
    rets = np.asarray(rets, dtype=float)
    if len(eq) < 2 or eq[0] <= 0:
        return dict(total=0.0, maxdd=0.0, sharpe=0.0, cagr=0.0, calmar=0.0)
    total = eq[-1] / eq[0] - 1.0
    peak = np.maximum.accumulate(eq)
    maxdd = float(((eq - peak) / np.where(peak > 0, peak, 1.0)).min())
    sd = rets.std()
    sharpe = float(rets.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0
    years = len(eq) / periods_per_year
    cagr = float((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) if years > 0 and eq[-1] > 0 else 0.0
    calmar = float(cagr / abs(maxdd)) if maxdd < -1e-9 else 0.0
    return dict(total=total, maxdd=maxdd, sharpe=sharpe, cagr=cagr, calmar=calmar)
```

- [ ] **Step 4: Запустить — убедиться что проходит**

Run: `python -m pytest tests/test_risk_machine.py::test_metrics_maxdd_and_calmar -v`
Expected: PASS.

- [ ] **Step 5: Проверка (коммит отложен)**

Run: `python -m pytest tests/test_risk_machine.py -q` — зелёные. НЕ коммитим.

---

### Task 6: backtest_portfolio (интегратор) + санити-совпадение с сырым трендом

**Files:**
- Modify: `examples/risk_machine.py`
- Test: `tests/test_risk_machine.py`

**Interfaces:**
- Consumes: `donchian_signal`, `circuit_breaker`, `vol_target_scalar`, `apply_caps`, `atr_array`.
- Produces: `backtest_portfolio(data, entry_n, exit_n, allow_short, risk_on=True, params=None) -> dict` где `data` = `list[(h, l, c)]` (выровненные по длине массивы), результат содержит `equity` (np.ndarray), `rets` (np.ndarray).
  `params` (dict, опц.) переопределяет дефолты: `target_vol, dd_soft, dd_hard, per_symbol_frac, gross_frac, risk_frac, atr_period, vol_window`.

**Поведение (псевдокод на бар t, после прогрева):**
1. P&L от удерживаемых позиций: `equity += Σ held_units[s]·(c_s[t]−c_s[t−1])`; `port_ret = pnl/equity_prev`.
2. `peak = max(peak, equity)`; `dd = (peak−equity)/peak`.
3. Если `risk_on`: `s_vol = vol_target_scalar(realized_vol(port_rets, vol_window)·√ppy, target_vol)`; `s_dd = circuit_breaker(dd, dd_soft, dd_hard)`. Иначе `s_vol=s_dd=1`.
4. Желаемые юниты: `u_s = dir_s[t]·risk_frac·equity/atr_s[t]` (если atr конечен и >0, иначе 0).
5. Масштаб: `u_s·=s_vol·s_dd`. Ноционалы `n_s=u_s·c_s[t]`. Если `risk_on`: `apply_caps(n, equity, per_symbol_frac, gross_frac)`; иначе без капов. Назад в юниты `u_s=n_s/c_s[t]`.
6. Косты на дельту: `equity −= Σ|u_s−held_units[s]|·c_s[t]·(FEE+SLIP)`; `held_units=u_s`.

- [ ] **Step 1: Написать падающий тест (санити: risk_off == сырой trend_basket на 1 символе)**

```python
# tests/test_risk_machine.py  (добавить)
from examples.risk_machine import backtest_portfolio
from examples import trend_basket


def _toy_series(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 0.3, n))
    c = np.abs(c) + 1.0
    h = c + rng.uniform(0.1, 0.5, n)
    l = c - rng.uniform(0.1, 0.5, n)
    return h, l, c


def test_risk_off_matches_raw_trend_single_symbol():
    h, l, c = _toy_series()
    entry_n, exit_n = 100, 50
    # сырой бэктестер trend_basket (risk_frac=0.01 по умолчанию)
    eq_raw, _, _ = trend_basket.backtest(h, l, c, entry_n, exit_n, allow_short=False,
                                         risk_frac=0.01, fee=FEE, slip=SLIP, atr_period=48)
    # портфель из одного символа, риск-слой ВЫКЛ -> должно совпасть
    res = backtest_portfolio([(h, l, c)], entry_n, exit_n, allow_short=False, risk_on=False)
    # длины equity-кривых совпадают, финал близок
    assert abs(res["equity"][-1] - eq_raw[-1]) < 1e-6 * eq_raw[-1]


def test_risk_on_reduces_drawdown():
    # тот же символ: риск-слой ВКЛ не должен УХУДШАТЬ просадку
    h, l, c = _toy_series(seed=3)
    off = backtest_portfolio([(h, l, c)], 100, 50, False, risk_on=False)
    on = backtest_portfolio([(h, l, c)], 100, 50, False, risk_on=True)
    m_off = metrics(off["equity"], off["rets"])
    m_on = metrics(on["equity"], on["rets"])
    assert m_on["maxdd"] >= m_off["maxdd"] - 1e-6        # просадка не глубже (ближе к 0)
```

Примечание для исполнителя: `trend_basket.backtest` возвращает `(equity_curve, rets, trades)` и начинает с `equity=1.0`, считая P&L прошлой позицией ДО ресайза — твой `backtest_portfolio` обязан повторить тот же порядок операций (см. псевдокод: сначала P&L удержанием, потом ресайз), и стартовать с `equity=1.0`. Прогрев: `warm = max(entry_n, exit_n, atr_period) + 1`, цикл с `t=warm`.

- [ ] **Step 2: Запустить — убедиться что падает**

Run: `python -m pytest tests/test_risk_machine.py::test_risk_off_matches_raw_trend_single_symbol -v`
Expected: FAIL (`cannot import name 'backtest_portfolio'`).

- [ ] **Step 3: Реализовать**

```python
# examples/risk_machine.py  (добавить)
_DEFAULTS = dict(target_vol=0.15, dd_soft=0.06, dd_hard=0.10, per_symbol_frac=0.20,
                 gross_frac=1.5, risk_frac=0.01, atr_period=48, vol_window=288)


def backtest_portfolio(data, entry_n, exit_n, allow_short, risk_on=True, params=None):
    """Причинный портфельный бэктест с риск-слоем. data = list[(h,l,c)] равной длины."""
    p = dict(_DEFAULTS)
    if params:
        p.update(params)
    n = len(data[0][2])
    S = len(data)
    sig = [donchian_signal(h, l, c, entry_n, exit_n, allow_short) for (h, l, c) in data]
    atrs = [atr_array(h, l, c, p["atr_period"]) for (h, l, c) in data]
    closes = [c for (_, _, c) in data]

    equity = 1.0
    peak = 1.0
    held = np.zeros(S)
    eq_curve, rets, port_hist = [], [], []
    warm = max(entry_n, exit_n, p["atr_period"]) + 1
    fee_slip = FEE + SLIP
    for t in range(warm, n):
        # 1. P&L удержанием (прошлой позицией) до ресайза
        pnl = sum(held[s] * (closes[s][t] - closes[s][t - 1]) for s in range(S))
        prev_eq = equity
        equity += pnl
        port_hist.append(pnl / prev_eq if prev_eq > 0 else 0.0)
        rets.append(pnl / equity if equity > 0 else 0.0)
        if equity <= 0:
            eq_curve.append(equity)
            continue
        # 2. просадка
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        # 3. множители риск-слоя
        if risk_on:
            if len(port_hist) >= 2:
                rv = float(np.std(port_hist[-p["vol_window"]:])) * np.sqrt(BARS_PER_YEAR)
            else:
                rv = 0.0
            s_vol = vol_target_scalar(rv, p["target_vol"])
            s_dd = circuit_breaker(dd, p["dd_soft"], p["dd_hard"])
        else:
            s_vol = s_dd = 1.0
        # 4. желаемые юниты
        u = np.zeros(S)
        for s in range(S):
            a = atrs[s][t]
            if np.isfinite(a) and a > 0:
                u[s] = sig[s][t] * p["risk_frac"] * equity / a
        # 5. масштаб + капы
        u *= s_vol * s_dd
        notion = np.array([u[s] * closes[s][t] for s in range(S)])
        if risk_on:
            notion = apply_caps(notion, equity, p["per_symbol_frac"], p["gross_frac"])
            u = np.array([notion[s] / closes[s][t] if closes[s][t] > 0 else 0.0
                          for s in range(S)])
        # 6. косты на дельту
        cost = sum(abs(u[s] - held[s]) * closes[s][t] * fee_slip for s in range(S))
        equity -= cost
        held = u
        eq_curve.append(equity)
    return {"equity": np.array(eq_curve), "rets": np.array(rets)}
```

- [ ] **Step 4: Запустить оба теста Задачи 6 — убедиться что проходят**

Run: `python -m pytest tests/test_risk_machine.py::test_risk_off_matches_raw_trend_single_symbol tests/test_risk_machine.py::test_risk_on_reduces_drawdown -v`
Expected: PASS оба.

- [ ] **Step 5: Проверка (коммит отложен)**

Run: `python -m pytest tests/test_risk_machine.py -q` — все зелёные. НЕ коммитим.

---

### Task 7: main() — сырой vs риск-обёрнутый на DOGE и корзине

**Files:**
- Modify: `examples/risk_machine.py`
- Test: ручной прогон (исследовательский вывод).

**Interfaces:**
- Consumes: `backtest_portfolio`, `metrics`, `load`, `instruments/universe.json`, CSV в `Data/`.
- Produces: `main()`; печать таблицы сырой vs риск-обёрнутый (maxDD, total, CAGR, Calmar, Sharpe) на DOGE (длинная история, OOS-хвост) и на корзине; сохранение в `examples/probe_out/risk_machine_2026-06-24.txt`.

- [ ] **Step 1: Реализовать main()**

```python
# examples/risk_machine.py  (добавить в конец)
import json

DATA = root / "Data"
UNIVERSE = root / "instruments" / "universe.json"


def _align(series_list):
    """Обрезать список (h,l,c) до общей минимальной длины (грубое выравнивание по хвосту)."""
    m = min(len(c) for (_, _, c) in series_list)
    return [(h[-m:], l[-m:], c[-m:]) for (h, l, c) in series_list]


def _row(tag, res):
    m = metrics(res["equity"], res["rets"])
    return (f"{tag:22s} | maxDD {m['maxdd']*100:6.1f}% | total {m['total']*100:+8.1f}% | "
            f"CAGR {m['cagr']*100:+7.1f}% | Calmar {m['calmar']:5.2f} | Sharpe {m['sharpe']:5.2f}")


def main():
    lines = []
    # --- DOGE: длинная история, OOS-хвост 40% ---
    doge = DATA / "DOGEUSDT_bybit_5m_2025-01-01_2026-06-04.csv"
    if doge.exists():
        _, h, l, c = load(str(doge))
        ts = int(len(c) * 0.60)                         # held-out хвост
        d = [(h[ts:], l[ts:], c[ts:])]
        for tag, ron in (("DOGE сырой", False), ("DOGE риск-слой", True)):
            res = backtest_portfolio(d, 2016, 288, allow_short=False, risk_on=ron)
            lines.append(_row(tag, res))
            print(lines[-1])

    # --- корзина альтов (74 дня, слабое доказательство) ---
    with open(UNIVERSE, encoding="utf-8") as f:
        u = json.load(f)
    span = f"{u['train'][0]}_{u['test'][1]}"
    series = []
    for sym in u["universe"]:
        pth = DATA / f"{sym}_bybit_5m_{span}.csv"
        if pth.exists():
            _, h, l, c = load(str(pth))
            series.append((h, l, c))
    if series:
        series = _align(series)
        n = len(series[0][2]); ts = int(n * 0.60)
        d = [(h[ts:], l[ts:], c[ts:]) for (h, l, c) in series]
        for tag, ron in (("корзина сырой", False), ("корзина риск-слой", True)):
            res = backtest_portfolio(d, 576, 144, allow_short=True, risk_on=ron)
            lines.append(_row(tag, res))
            print(lines[-1])

    out = root / "examples" / "probe_out" / "risk_machine_2026-06-24.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nсохранено: {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Прогнать модуль**

Run: `python -m examples.risk_machine`
Expected: печать строк «сырой» и «риск-слой» для DOGE и корзины; файл сохранён. Интерпретация: у строки «риск-слой» maxDD должен быть ближе к 0 (в идеале ≥ −10%), Calmar не хуже сырого.

- [ ] **Step 3: Проверка (коммит отложен)**

Run: `python -m pytest tests/test_risk_machine.py -q` — все зелёные. НЕ коммитим. Зафиксировать в ответе юзеру цифры сырой vs риск-слой и держится ли просадка у ~10% на DOGE OOS.

---

## Self-Review (выполнено автором плана)

**1. Покрытие спека:** Слой 1 (Donchian) → Task 1. Слой 2 (vol-target сайзинг) → внутри Task 6 (u_s ∝ risk_frac·equity/atr). Слой 3: портфельный vol-target → Task 3+6, circuit-breaker → Task 2+6, кап гросса/символа → Task 4+6. Слой 4 (харнесс+метрики) → Task 5+7. No-lookahead → тест в Task 1 (сигнал) + причинная конструкция в Task 6. Санити-совпадение с сырым → Task 6. Сравнение сырой vs риск + DOGE/корзина → Task 7. Поправка на корреляцию помечена в спеке как опц. — в YAGNI-объёме реализован кап гросса (основной механизм); парную корреляцию не делаем (опц.).

**2. Плейсхолдеры:** не найдено — весь код приведён, дефолты конкретны.

**3. Согласованность типов:** `donchian_signal/circuit_breaker/vol_target_scalar/apply_caps/metrics/backtest_portfolio` — имена и сигнатуры совпадают между задачами и вызовами в Task 6/7. `data = list[(h,l,c)]`, результат `{"equity","rets"}` — едино.

**Известное упрощение:** гистерезис брейкера (набирать медленнее, чем резать) в спеке — под «краевые случаи»; в этом плане не реализован (YAGNI для v0). Если на прогоне Task 7 увидим дёрганье экспозиции — добавим отдельной задачей.
