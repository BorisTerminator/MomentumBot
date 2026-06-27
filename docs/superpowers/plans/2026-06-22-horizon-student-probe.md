# Horizon-Student Probe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Измерить, на каком горизонте прогноза (1ч/6ч/1д/3д) OHLCV DOGE становится предсказуемым — обучить ученика-классификатора на реальных фичах предсказывать направление учителя-оракула, развернуть AUC по горизонту, и где AUC>0.5 проверить net% через `TradingEnv`.

**Architecture:** Один исследовательский скрипт `examples/horizon_student_probe.py` из изолированных функций (labels → htf_features → build_dataset → fit_eval → tradeable_net → main). Чистые функции тестируются юнит-тестами (ключевой — отсутствие лукэхеда в HTF-фичах); интеграция валидируется прогоном. Движок `engine/` не трогаем.

**Tech Stack:** Python, numpy, pandas, scikit-learn (`HistGradientBoostingClassifier`, `LogisticRegression`), существующие `engine.Environment` / `TradingEnv` / `SimConfig`.

## Global Constraints

- **НЕ коммитить** (явная просьба юзера): всё держим в рабочем дереве, шаги «Commit» заменены на «Checkpoint: прогнать тест/скрипт». Финальный коммит — только по отдельной просьбе.
- Запуск только через `python -m examples.horizon_student_probe` (пакет `examples` затеняется site-packages).
- Косты MEXC: `SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)`.
- Сплит: `val_frac=0.15` с конца ряда (честный OOS), `EpisodeConfig(val_frac=0.15, warmup_bars=1*1440, episode_bars=2*1440, last_day_guard=1440)`.
- Фичи движка: `FeatureConfig(stack_n=5)` (→ 67 значений, как в обучении).
- Горизонты (в 1m-барах): `HORIZONS = {"1h": 60, "6h": 360, "1d": 1440, "3d": 4320}`.
- Данные: `Data/DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv` (748 330 баров).
- Никакого лукэхеда в ФИЧАХ (метки `y` используют будущее — это нормально, это цель прогноза).
- Все массивы фич — `float32`.

---

### Task 1: Метки учителя `labels()` + порог горизонта

**Files:**
- Create: `examples/horizon_student_probe.py`
- Test: `tests/test_horizon_student_probe.py`

**Interfaces:**
- Produces: `labels(close: np.ndarray, h: int, thr: float) -> tuple[np.ndarray, np.ndarray]` → `(y, mask)`, где `y[i]=1` если будущая доходность за `h` баров >0 иначе 0; `mask[i]=True` если `i+h < n` И `|fwd| >= thr` (иначе строка исключается). `thr_for(h: int) -> float`.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_horizon_student_probe.py
import numpy as np
from examples.horizon_student_probe import labels, thr_for


def test_labels_sign_deadband_and_tail():
    close = np.array([100., 101., 100., 110., 100.])  # n=5
    y, mask = labels(close, h=1, thr=0.02)            # порог 2%
    # fwd: +1%, -0.99%, +10%, -9.09%, (хвост)
    assert y[0] == 1 and y[1] == 0 and y[2] == 1 and y[3] == 0
    assert mask[0] == False     # |+1%| < 2% -> дедбенд
    assert mask[1] == False     # |-0.99%| < 2% -> дедбенд
    assert mask[2] == True      # +10% >= 2%
    assert mask[3] == True      # -9.09% >= 2%
    assert mask[4] == False     # хвост: i+h >= n


def test_thr_scales_with_horizon():
    assert thr_for(60) < thr_for(1440)   # дневной порог больше часового
```

- [ ] **Step 2: Прогнать — убедиться, что падает**

Run: `cd "c:/Data/Visual Studio/Торговля/MomentumBot" && python -m pytest tests/test_horizon_student_probe.py -v`
Expected: FAIL — `ModuleNotFoundError`/`ImportError` (функций нет).

- [ ] **Step 3: Минимальная реализация (шапка модуля + функции)**

```python
# examples/horizon_student_probe.py
"""horizon_student_probe — на каком горизонте OHLCV становится предсказуемым.

Учитель = оракул (знак будущей доходности за горизонт h). Ученик = классификатор на реальных
фичах (67 движковых + HTF-блок), учится предсказывать метку учителя. Свип h=1ч/6ч/1д/3д:
главная метрика — ROC-AUC на честном OOS (val-хвост). Где AUC>0.5 — гоним предсказания через
TradingEnv (косты MEXC) и смотрим net%. См. docs/superpowers/specs/2026-06-22-horizon-student-probe-design.md.

Запуск: python -m examples.horizon_student_probe
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import numpy as np


def thr_for(h: int) -> float:
    """Порог дедбенда метки, растёт с горизонтом (~√h): мелкие шумовые ходы выкидываем."""
    return 0.001 * (h / 60.0) ** 0.5      # 1ч≈0.10%, 6ч≈0.245%, 1д≈0.49%, 3д≈0.85%


def labels(close: np.ndarray, h: int, thr: float):
    """Метка направления учителя за h баров + маска валидных строк (дедбенд + хвост)."""
    close = np.asarray(close, dtype=np.float64)
    n = close.shape[0]
    fwd = np.full(n, np.nan)
    fwd[:n - h] = (close[h:] - close[:n - h]) / close[:n - h]
    y = (fwd > 0).astype(np.int8)
    mask = np.isfinite(fwd) & (np.abs(fwd) >= thr)
    return y, mask
```

- [ ] **Step 4: Прогнать — убедиться, что проходит**

Run: `python -m pytest tests/test_horizon_student_probe.py -v`
Expected: PASS (2 теста).

- [ ] **Step 5: Checkpoint (без коммита)** — тесты зелёные, идём дальше.

---

### Task 2: HTF-фичи `htf_features()` + тест отсутствия лукэхеда

**Files:**
- Modify: `examples/horizon_student_probe.py`
- Test: `tests/test_horizon_student_probe.py`

**Interfaces:**
- Consumes: numpy.
- Produces: `htf_features(bars) -> tuple[np.ndarray, list[str]]` → матрица `[n_bars × n_htf]` (float32, причинно) и имена. `bars` — список объектов с полями `.high/.low/.close` (engine `Bar`).

- [ ] **Step 1: Написать падающий тест (КЛЮЧЕВОЙ — защита от утечки будущего)**

```python
def test_htf_no_lookahead():
    import pandas as pd
    from examples.horizon_student_probe import htf_features

    class B:
        def __init__(self, c):
            self.high = c * 1.001; self.low = c * 0.999; self.close = c

    rng = np.random.default_rng(0)
    base = [B(c) for c in 100 + np.cumsum(rng.normal(0, 0.5, 6000))]
    m_full, names = htf_features(base)
    # добавляем БУДУЩИЕ бары — строки прошлого не должны измениться
    extra = [B(c) for c in 100 + np.cumsum(rng.normal(0, 0.5, 200))]
    m_more, _ = htf_features(base + extra)
    i = 5000
    assert np.allclose(m_full[i], m_more[i], equal_nan=True), "утечка будущего в HTF-фичи!"
    assert len(names) == m_full.shape[1] and m_full.shape[0] == len(base)
```

- [ ] **Step 2: Прогнать — убедиться, что падает**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_htf_no_lookahead -v`
Expected: FAIL — `htf_features` не определена.

- [ ] **Step 3: Реализация (векторно через pandas, все окна — назад)**

```python
def _clip(s, lo, hi):
    return s.clip(lower=lo, upper=hi)


def htf_features(bars):
    """Причинные HTF-фичи из 1m OHLCV (только прошлое). Возвращает (float32-матрица, имена)."""
    import pandas as pd
    close = pd.Series([b.close for b in bars], dtype="float64")
    high = pd.Series([b.high for b in bars], dtype="float64")
    low = pd.Series([b.low for b in bars], dtype="float64")

    tr = (high - low)                                   # простой масштаб волатильности
    atr = tr.rolling(1440, min_periods=60).mean().replace(0, np.nan)
    ret1m = close.pct_change()

    feats = {}
    for name, w in (("ret_1h", 60), ("ret_4h", 240), ("ret_1d", 1440), ("ret_3d", 4320)):
        feats[name] = _clip((close - close.shift(w)) / atr, -5, 5) / 5

    ema = close.ewm(span=600, min_periods=60).mean()    # ~10ч EMA
    feats["ema_slope"] = _clip((ema - ema.shift(60)) / atr, -5, 5) / 5

    for name, w in (("donch_1d", 1440), ("donch_3d", 4320)):
        hi = high.rolling(w, min_periods=60).max()
        lo = low.rolling(w, min_periods=60).min()
        feats[name] = ((close - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)

    rvol_1h = ret1m.rolling(60, min_periods=10).std()
    rvol_1d = ret1m.rolling(1440, min_periods=60).std()
    feats["rvol_1h"] = _clip(rvol_1h * 100, 0, 5) / 5
    feats["vol_regime"] = _clip(rvol_1h / rvol_1d.replace(0, np.nan), 0, 3) / 3

    hi1d = high.rolling(1440, min_periods=60).max()
    lo1d = low.rolling(1440, min_periods=60).min()
    feats["dist_hi_1d"] = _clip((hi1d - close) / atr, 0, 10) / 10
    feats["dist_lo_1d"] = _clip((close - lo1d) / atr, 0, 10) / 10

    names = list(feats.keys())
    mat = np.column_stack([feats[n].to_numpy() for n in names])
    mat = np.nan_to_num(mat, nan=0.0).astype(np.float32)
    return mat, names
```

- [ ] **Step 4: Прогнать — убедиться, что проходит**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_htf_no_lookahead -v`
Expected: PASS.

- [ ] **Step 5: Checkpoint (без коммита)**

---

### Task 3: Сборщик датасета `build_dataset()`

**Files:**
- Modify: `examples/horizon_student_probe.py`
- Test: `tests/test_horizon_student_probe.py`

**Interfaces:**
- Consumes: `htf_features`, engine `Environment`, конфиги из Global Constraints.
- Produces: `build_dataset(bars, sim, level, feat, epi) -> dict` с ключами: `X` (float32 `[n_rows × (67+n_htf)]`), `idx` (int `[n_rows]` — индекс 1m-бара каждой строки), `close` (float64 `[n_bars]`), `htf_names` (list). Строки — только бары, где движок выдал вектор фич.

- [ ] **Step 1: Написать тест (на коротком срезе)**

```python
def test_build_dataset_shapes_and_alignment():
    from engine.loader import load_1m
    from engine.config import SimConfig, EpisodeConfig
    from engine.levels.config import LevelConfig
    from engine.features import FeatureConfig
    from examples.horizon_student_probe import build_dataset, DATA

    bars = load_1m(DATA)[:20000]
    sim = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)
    epi = EpisodeConfig(val_frac=0.15, warmup_bars=1*1440, episode_bars=2*1440, last_day_guard=1440)
    d = build_dataset(bars, sim, LevelConfig(), FeatureConfig(stack_n=5), epi)

    assert d["X"].shape[0] == len(d["idx"]) > 0
    assert d["X"].shape[1] == 67 + len(d["htf_names"])
    assert d["X"].dtype == np.float32
    assert d["idx"].max() < len(bars) and (np.diff(d["idx"]) > 0).all()  # строго растут
    assert len(d["close"]) == len(bars)
```

- [ ] **Step 2: Прогнать — убедиться, что падает**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_build_dataset_shapes_and_alignment -v`
Expected: FAIL — `build_dataset` не определена.

- [ ] **Step 3: Реализация**

```python
from engine.config import SimConfig, EpisodeConfig
from engine.levels.config import LevelConfig
from engine.features import FeatureConfig
from engine.environment import Environment

DATA = str(root / "Data" / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv")


def build_dataset(bars, sim, level, feat, epi):
    """Один проход среды (sequential): на каждом баре с фичами пишем [env(67) + HTF]."""
    htf_mat, htf_names = htf_features(bars)
    close = np.asarray([b.close for b in bars], dtype=np.float64)
    env = Environment(bars, sim_config=sim, level_config=level,
                      feature_config=feat, episode_config=epi)

    rows, idxs = [], []
    _, _, features = env.reset_sequential()
    while True:
        if features is not None:
            i = env.step_index - 1
            rows.append(np.concatenate([np.asarray(features, dtype=np.float32), htf_mat[i]]))
            idxs.append(i)
        if env.done():
            break
        _, _, features = env.step()

    X = np.asarray(rows, dtype=np.float32)
    return {"X": X, "idx": np.asarray(idxs, dtype=np.int64),
            "close": close, "htf_names": htf_names}
```

- [ ] **Step 4: Прогнать — убедиться, что проходит**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_build_dataset_shapes_and_alignment -v`
Expected: PASS.

- [ ] **Step 5: Checkpoint (без коммита)**

---

### Task 4: Ученик и оценка `fit_eval()`

**Files:**
- Modify: `examples/horizon_student_probe.py`
- Test: `tests/test_horizon_student_probe.py`

**Interfaces:**
- Consumes: scikit-learn.
- Produces: `fit_eval(Xtr, ytr, Xva, yva) -> dict` с ключами `lin_auc`, `gbm_auc`, `gbm_acc`, `base_rate`, `n_tr`, `n_va`, и `model` (обученный `HistGradientBoostingClassifier`).

- [ ] **Step 1: Написать тест (на разделимых синтетических данных AUC≈1)**

```python
def test_fit_eval_separable_gives_high_auc():
    from examples.horizon_student_probe import fit_eval
    rng = np.random.default_rng(0)
    Xtr = rng.normal(size=(2000, 5)).astype(np.float32)
    ytr = (Xtr[:, 0] > 0).astype(np.int8)            # сигнал в 0-й фиче
    Xva = rng.normal(size=(800, 5)).astype(np.float32)
    yva = (Xva[:, 0] > 0).astype(np.int8)
    r = fit_eval(Xtr, ytr, Xva, yva)
    assert r["gbm_auc"] > 0.9 and r["lin_auc"] > 0.9
    assert hasattr(r["model"], "predict_proba")
```

- [ ] **Step 2: Прогнать — убедиться, что падает**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_fit_eval_separable_gives_high_auc -v`
Expected: FAIL — `fit_eval` не определена.

- [ ] **Step 3: Реализация**

```python
def fit_eval(Xtr, ytr, Xva, yva):
    """Линейный (логрег) и нелинейный (GBM) ученики. AUC/acc на val + обученный GBM."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, accuracy_score

    lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lin.fit(Xtr, ytr)
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                         l2_regularization=1.0, random_state=0)
    gbm.fit(Xtr, ytr)

    p_lin = lin.predict_proba(Xva)[:, 1]
    p_gbm = gbm.predict_proba(Xva)[:, 1]
    return {"lin_auc": float(roc_auc_score(yva, p_lin)),
            "gbm_auc": float(roc_auc_score(yva, p_gbm)),
            "gbm_acc": float(accuracy_score(yva, (p_gbm > 0.5).astype(int))),
            "base_rate": float(np.mean(yva)),
            "n_tr": int(len(ytr)), "n_va": int(len(yva)), "model": gbm}
```

- [ ] **Step 4: Прогнать — убедиться, что проходит**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_fit_eval_separable_gives_high_auc -v`
Expected: PASS.

- [ ] **Step 5: Checkpoint (без коммита)**

---

### Task 5: Торгуемый net% `tradeable_net()`

**Files:**
- Modify: `examples/horizon_student_probe.py`
- Test: `tests/test_horizon_student_probe.py`

**Interfaces:**
- Consumes: `htf_features`, `Environment`, `TradingEnv`, `RewardConfig`, обученный GBM.
- Produces: `tradeable_net(model, val_bars, sim, level, feat, epi, margin=0.05) -> dict` с `net_pct`, `n_trades`, `win_rate`, `equity`, `buy_hold`. Гонит предсказания ученика (направление по `predict_proba` с зоной нейтральности `margin`) через `TradingEnv` на `val_bars`, косты MEXC.

- [ ] **Step 1: Написать тест (санити: прогон отрабатывает и считает net)**

```python
def test_tradeable_net_runs():
    from engine.loader import load_1m
    from engine.config import SimConfig, EpisodeConfig
    from engine.levels.config import LevelConfig
    from engine.features import FeatureConfig
    from examples.horizon_student_probe import build_dataset, fit_eval, tradeable_net, labels, thr_for, DATA

    bars = load_1m(DATA)[:30000]
    sim = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)
    epi = EpisodeConfig(val_frac=0.15, warmup_bars=1*1440, episode_bars=2*1440, last_day_guard=1440)
    d = build_dataset(bars, sim, LevelConfig(), FeatureConfig(stack_n=5), epi)
    y, mask = labels(d["close"], 60, thr_for(60))
    ys, m = y[d["idx"]], mask[d["idx"]]
    r = fit_eval(d["X"][m], ys[m], d["X"][m], ys[m])     # обучаем на чём есть (санити)
    out = tradeable_net(r["model"], bars[25000:], sim, LevelConfig(),
                        FeatureConfig(stack_n=5), epi)
    assert "net_pct" in out and "win_rate" in out and isinstance(out["net_pct"], float)
```

- [ ] **Step 2: Прогнать — убедиться, что падает**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_tradeable_net_runs -v`
Expected: FAIL — `tradeable_net` не определена.

- [ ] **Step 3: Реализация**

```python
from engine.rl import RewardConfig, TradingEnv
from engine.strategy.report import summarize

# чистая награда: без штрафов/стопа — направление полностью у ученика
_REWARD = RewardConfig(reward_scale=10.0, per_trade_episode=False, stop_atr_mult=0.0,
                       w_dense=1.0, lam_gain=0.0, lam_loss=0.0, trade_penalty=0.0,
                       min_hold_bars=0, giveback_penalty=0.0)


def tradeable_net(model, val_bars, sim, level, feat, epi, margin=0.05):
    """Прогон предсказаний ученика через TradingEnv на val_bars (косты MEXC)."""
    htf_mat, _ = htf_features(val_bars)
    env = Environment(val_bars, sim_config=sim, level_config=level,
                      feature_config=feat, episode_config=epi)
    tenv = TradingEnv(env, _REWARD)
    tenv.reset(options={"mode": "sequential"})

    def _dir(features, i):
        if features is None:
            return 0
        x = np.concatenate([np.asarray(features, dtype=np.float32), htf_mat[i]]).reshape(1, -1)
        p = float(model.predict_proba(x)[0, 1])
        return 1 if p > 0.5 + margin else (-1 if p < 0.5 - margin else 0)

    done = False
    while not done:
        feats = tenv._last_features
        desired = _dir(feats, env.step_index - 1)
        if not tenv._in_position:
            action = 1 if desired > 0 else (2 if desired < 0 else 0)
        elif tenv._side > 0:
            action = 0 if desired > 0 else 2
        else:
            action = 0 if desired < 0 else 1
        mask = tenv.action_masks()
        if not mask[action]:
            action = 0
        _, _, term, trunc, _ = tenv.step(action)
        done = term or trunc

    s = summarize(env._sim.trades)
    bh = (val_bars[-1].close / val_bars[0].close - 1.0) * 100.0
    return {"net_pct": float(s["net_pct_sum"]) if s["n"] else 0.0,
            "n_trades": int(s["n"]), "win_rate": float(s["win_rate"]) if s["n"] else 0.0,
            "equity": float(env.equity), "buy_hold": float(bh)}
```

> Примечание: `tenv._last_features` доступен после `reset`/`step` (см. `engine/rl/trading_env.py`). На первом шаге берётся стартовое наблюдение из `reset`.

- [ ] **Step 4: Прогнать — убедиться, что проходит**

Run: `python -m pytest tests/test_horizon_student_probe.py::test_tradeable_net_runs -v`
Expected: PASS.

- [ ] **Step 5: Checkpoint (без коммита)**

---

### Task 6: Оркестрация `main()` — свип + отчёт + сохранение, полный прогон

**Files:**
- Modify: `examples/horizon_student_probe.py`

**Interfaces:**
- Consumes: все функции выше.
- Produces: `main()`; запись `examples/probe_out/horizon_student_<date>.txt`.

- [ ] **Step 1: Реализация `main()`**

```python
HORIZONS = {"1h": 60, "6h": 360, "1d": 1440, "3d": 4320}
AUC_TRADE_THR = 0.53      # порог, выше которого гоняем net% через среду


def main():
    from engine.loader import load_1m
    sim = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)
    level = LevelConfig()
    feat = FeatureConfig(stack_n=5)
    epi = EpisodeConfig(val_frac=0.15, warmup_bars=1*1440, episode_bars=2*1440, last_day_guard=1440)

    bars = load_1m(DATA)
    n_train = len(bars) - int(len(bars) * epi.val_frac)
    print(f"баров: {len(bars):,} | train: {n_train:,} | val: {len(bars)-n_train:,}")

    print("сборка датасета (проход среды по всему ряду)…")
    d = build_dataset(bars, sim, level, feat, epi)
    is_train = d["idx"] < n_train
    print(f"строк с фичами: {len(d['idx']):,} | фич: {d['X'].shape[1]} "
          f"(67 движковых + {len(d['htf_names'])} HTF)")

    lines = ["гор | n_train | n_val | base | AUC(lin) | AUC(gbm) | acc | net% | WR | сделок"]
    val_bars = bars[n_train:]
    for tag, h in HORIZONS.items():
        y, mask = labels(d["close"], h, thr_for(h))
        ys, m = y[d["idx"]], mask[d["idx"]]
        tr = is_train & m
        va = (~is_train) & m
        if ys[tr].min() == ys[tr].max() or ys[va].min() == ys[va].max():
            lines.append(f"{tag}: вырожденный класс после дедбенда — пропуск")
            continue
        r = fit_eval(d["X"][tr], ys[tr], d["X"][va], ys[va])
        row = (f"{tag} | {r['n_tr']:,} | {r['n_va']:,} | {r['base_rate']:.2f} | "
               f"{r['lin_auc']:.3f} | {r['gbm_auc']:.3f} | {r['gbm_acc']:.3f}")
        if r["gbm_auc"] > AUC_TRADE_THR:
            net = tradeable_net(r["model"], val_bars, sim, level, feat, epi)
            row += (f" | {net['net_pct']:+.2f} | {net['win_rate']:.0f}% | {net['n_trades']}")
        else:
            row += " | — (AUC≤порога) | — | —"
        lines.append(row)
        print(row)

    out_dir = root / "examples" / "probe_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "horizon_student_2026-06-22.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nсохранено: {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Полный прогон зонда**

Run: `cd "c:/Data/Visual Studio/Торговля/MomentumBot" && python -m examples.horizon_student_probe`
Expected: печатает строку по каждому горизонту (AUC lin/gbm, acc, и net%/WR где AUC>0.53), сохраняет файл. Прогон может занять несколько минут (проход 748k баров + обучение 4 моделей).

- [ ] **Step 3: Интерпретация результата (записать вывод)**

Прочитать таблицу и зафиксировать (в ответе юзеру + обновить память [[oracle-positive-control]] / создать новую заметку):
- AUC(1ч) ≈ 0.5? (ожидаемо, совпадает с тестами 1–4)
- Растёт ли AUC к 1д/3д? Где переходит 0.53?
- На горизонтах с AUC>0.53 — net% бьёт косты (>0) или нет?
- Вывод: найден торгуемый горизонт ИЛИ OHLCV не предсказуем ни на каком горизонте.

- [ ] **Step 4: Checkpoint (без коммита)** — финальный коммит только по отдельной просьбе юзера.

---

## Self-Review

**1. Покрытие спека:**
- §1 Сборщик датасета → Task 3 ✓
- §2 HTF-фичи → Task 2 ✓ (+ тест лукэхеда)
- §3 Метки учителя (дедбенд, хвост) → Task 1 ✓
- §4 Ученик (GBM + линейный контраст), AUC/acc/base-rate → Task 4 ✓
- §5 Торгуемый net% (условный, AUC>порога) → Task 5 + Task 6 ✓
- Свип горизонтов + таблица + сохранение → Task 6 ✓
- Тест отсутствия лукэхеда (критерий готовности) → Task 2 ✓
- Честный OOS-split (val-хвост) → Task 6 (`is_train = idx < n_train`) ✓
- Краевые: вырожденный класс → Task 6 (пропуск); ATR=0 → Task 2 (`replace(0, nan)`+`nan_to_num`) ✓

**2. Плейсхолдеры:** нет «TBD/TODO», весь код приведён.

**3. Согласованность типов:** `build_dataset` отдаёт `X/idx/close/htf_names`; `fit_eval` отдаёт `model` (тот же объект GBM, что принимает `tradeable_net`); `labels` отдаёт `(y, mask)` — используется одинаково в Task 5/6; `thr_for` единообразен. Имена функций совпадают между задачами.

Замечаний нет.
