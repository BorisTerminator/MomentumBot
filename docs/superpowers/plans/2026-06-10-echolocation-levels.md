# Echolocation Levels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Заменить «уровневый» Блок D в `FeatureExtractor` (10 признаков от текущей цены) на 7-признаковую «эхолокацию» с подвижным якорём (поиск = текущая цена; сделка = замороженная цена входа) + debug-оверлей якоря/коридора в визуализаторе.

**Architecture:** Логика остаётся **инлайн** в `FeatureExtractor._emit` (отдельный класс не вводим). Состояние якоря — поля экземпляра (`_anchor`, `_net_sign`, `_corridor_target`), обновляются каждый тик из `state.positions` (латч на первом входе, заморозка при доборе, re-latch на перевороте, авто-сброс на флэте) + публичный `reset()`. Признаки D1–D7 считаются от якоря `a`; единственный «свежий» в сделке — `corridor_pos` (прогресс текущей цены к брекет-стене). Viz переиспользует существующие `hline`-оверлеи с новыми именованными стилями.

**Tech Stack:** Python 3.12, NumPy, pytest. Файлы: `engine/features/{config,extractor}.py`, `engine/viz_recorder.py`, `examples/baseline_run.py`, тесты в `tests/`.

**Спецификация:** [docs/superpowers/specs/2026-06-10-echolocation-levels-design.md](../specs/2026-06-10-echolocation-levels-design.md) (Спек №3.1).

---

## Файловая структура

| Файл | Что меняется |
|---|---|
| `engine/features/config.py` | Убрать `level_k`, `prox_scale_atr`; добавить `wall_dist_clamp_pct`, `reach_clamp_pct`, `echo_clamp`, `corridor_clamp`, `corridor_atr_k`. |
| `engine/features/extractor.py` | Поля якоря в `__init__`; `_update_anchor`, `reset`, свойство `anchor`, `debug_overlays`; замена `_stack_names`/`_single_names` и Блока D в `_emit` на эхолокацию. |
| `engine/viz_recorder.py` | Два стиля в `_DEFAULT_STYLES`: `anchor`, `corridor`. |
| `examples/baseline_run.py` | Подмешать `fx.debug_overlays()` в `overlays`. |
| `tests/test_features_config.py` | Обновить под новые поля конфига. |
| `tests/test_features_extractor.py` | Обновить размерности (26→23, 27→24, 86→67) и `test_ranges_within_bounds` под `corridor_pos`. |
| `tests/test_echolocation.py` | **Новый** — поведение D1–D7 и жизненный цикл якоря. |

---

## Task 1: Конфиг — заменить уровневые параметры

**Files:**
- Modify: `engine/features/config.py:16,19` (и добавить поля)
- Test: `tests/test_features_config.py`

- [ ] **Step 1: Обновить тест конфига под новые поля**

Заменить в `tests/test_features_config.py` строки про `level_k` и `prox_scale_atr` и дописать новые поля. Итоговый `test_defaults_match_spec`:

```python
def test_defaults_match_spec():
    cfg = FeatureConfig()
    assert cfg.atr_period == 14
    assert cfg.rsi_period == 14
    assert cfg.ema_fast == 12
    assert cfg.ema_slow == 26
    assert cfg.ret_horizons == (1, 2, 6)
    assert cfg.vol_sma_period == 20
    assert cfg.vol_sma_short == 5
    assert cfg.vol_sma_long == 20
    assert cfg.atr_sma_period == 50
    assert cfg.dist_clamp_atr == 5.0
    assert cfg.ret_clamp_atr == 5.0
    assert cfg.rvol_clamp == 5.0
    assert cfg.upnl_clamp_atr == 10.0
    assert cfg.pos_bars_cap == 288
    assert cfg.exposure_clamp == 2.0
    assert cfg.stack_n == 1
    # эхолокация (Спек №3.1)
    assert cfg.wall_dist_clamp_pct == 0.05
    assert cfg.reach_clamp_pct == 0.15
    assert cfg.echo_clamp == 2.0
    assert cfg.corridor_clamp == 1.5
    assert cfg.corridor_atr_k == 5.0
```

- [ ] **Step 2: Запустить тест — убедиться, что падает**

Run: `python -m pytest tests/test_features_config.py::test_defaults_match_spec -v`
Expected: FAIL — `AttributeError: 'FeatureConfig' object has no attribute 'wall_dist_clamp_pct'` (а также падение на старых `level_k`/`prox_scale_atr` после правки полей ниже).

- [ ] **Step 3: Правка `FeatureConfig`**

В `engine/features/config.py` удалить две строки:

```python
    level_k: int = 2                        # уровней на сторону
```
и
```python
    prox_scale_atr: float = 3.0             # масштаб lvl_prox
```

Добавить (после `rvol_clamp`, перед `upnl_clamp_atr`) блок эхолокации:

```python
    wall_dist_clamp_pct: float = 0.05       # потолок относит. дистанции до ближайшей стены
    reach_clamp_pct: float = 0.15           # потолок охвата до дальней стены
    echo_clamp: float = 2.0                 # потолок суммарного эха стороны
    corridor_clamp: float = 1.5             # потолок corridor_pos (пробой за стену)
    corridor_atr_k: float = 5.0             # масштаб ATR-fallback для corridor_pos
```

- [ ] **Step 4: Запустить тест — убедиться, что проходит**

Run: `python -m pytest tests/test_features_config.py -v`
Expected: PASS (3 теста).

- [ ] **Step 5: Коммит**

```bash
git add engine/features/config.py tests/test_features_config.py
git commit -m "feat(features): swap level params for echolocation config (Спек №3.1)"
```

---

## Task 2: Жизненный цикл якоря

Вводим состояние якоря и его обновление из позиций. Блок D пока **старый** — здесь проверяем только сам якорь через свойство `fx.anchor`.

**Files:**
- Modify: `engine/features/extractor.py` (`__init__`, начало `_emit`, новые методы)
- Test: `tests/test_echolocation.py` (создаём файл с билдерами + тесты якоря)

- [ ] **Step 1: Создать тест-файл с билдерами и тестами якоря**

Создать `tests/test_echolocation.py`:

```python
import numpy as np

from engine.state import Bar, MarketState
from engine.orders import Position, Side
from engine.levels.types import HLevel, LevelView
from engine.features.config import FeatureConfig
from engine.features.extractor import FeatureExtractor

BAR = 300_000


def _bars(n):
    """n закрытых 5m-баров с постоянным диапазоном → ATR>0, моментум≈0."""
    return [Bar(i * BAR, 100.0, 101.0, 99.0, 100.0, 10.0, i * BAR + 299_999)
            for i in range(n)]


def _lv(price, strength=1.0):
    return HLevel(price=price, strength=strength, touches=1, last_touch=0, created_at=0)


def _pos(entry_price, side=Side.BUY, qty=1.0, entry_time=0):
    return Position(id=1, side=side, qty=qty, entry_price=entry_price,
                    entry_time=entry_time)


def _make_fx(cfg=None, n_warm=21):
    """Прогреваем экстрактор n_warm закрытыми барами (без позиций/уровней)."""
    fx = FeatureExtractor(cfg or FeatureConfig())
    bars = _bars(n_warm)
    for i in range(n_warm):
        closed = bars[:i + 1]
        st = MarketState(now=closed[-1].close_time, price=100.0, closed_5m=closed,
                         forming_5m=None, new_5m_closed=True, positions=[],
                         equity=1000.0, cash=0.0, open_orders=[], fills=[])
        fx.update(st, LevelView(levels=[], channel=None, price=100.0))
    return fx, bars


def _step(fx, bars, price, positions, levels, now=None):
    closed = bars[:]
    if now is None:
        now = closed[-1].close_time + 60_000
    st = MarketState(now=now, price=price, closed_5m=closed, forming_5m=None,
                     new_5m_closed=False, positions=positions, equity=1000.0,
                     cash=0.0, open_orders=[], fills=[])
    vec = fx.update(st, LevelView(levels=levels, channel=None, price=price))
    idx = {nm: i for i, nm in enumerate(fx.names)}
    return vec, idx


# --- якорь ---------------------------------------------------------------

def test_anchor_none_when_flat():
    fx, bars = _make_fx()
    _step(fx, bars, price=100.0, positions=[], levels=[])
    assert fx.anchor is None


def test_anchor_latches_first_entry():
    fx, bars = _make_fx()
    _step(fx, bars, price=100.0, positions=[_pos(100.0, entry_time=0)], levels=[])
    assert fx.anchor == 100.0


def test_anchor_frozen_on_pyramid():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, qty=1.0, entry_time=0)], [])
    # добор в ту же сторону, новая нога позже и по другой цене
    _step(fx, bars, 104.0, [_pos(100.0, qty=1.0, entry_time=0),
                            Position(id=2, side=Side.BUY, qty=1.0,
                                     entry_price=104.0, entry_time=BAR)], [])
    assert fx.anchor == 100.0          # якорь не сдвинулся


def test_anchor_relatches_on_flip():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, side=Side.BUY, entry_time=0)], [])
    _step(fx, bars, 108.0, [_pos(108.0, side=Side.SELL, entry_time=BAR)], [])
    assert fx.anchor == 108.0


def test_anchor_auto_resets_on_flat():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, entry_time=0)], [])
    _step(fx, bars, 103.0, [], [])
    assert fx.anchor is None


def test_reset_forces_search_mode():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, entry_time=0)], [])
    fx.reset()
    assert fx.anchor is None
```

- [ ] **Step 2: Запустить — убедиться, что падает**

Run: `python -m pytest tests/test_echolocation.py -v`
Expected: FAIL — `AttributeError: 'FeatureExtractor' object has no attribute 'anchor'`.

- [ ] **Step 3: Добавить состояние и методы якоря**

В `engine/features/extractor.py`, в конце `__init__` (после `self._last_stack = None`) добавить:

```python
        # --- состояние якоря эхолокации (Спек №3.1) ---
        self._anchor = None          # None = режим поиска (a = текущая цена)
        self._net_sign = 0           # знак нетто-позиции на прошлом тике
        self._corridor_target = None # цена стены-цели corridor_pos (для viz)
```

Добавить методы класса (например, сразу после `update`):

```python
    @property
    def anchor(self):
        return self._anchor

    def reset(self):
        """Принудительный сброс якоря в режим поиска (вызывать на выходе из сделки)."""
        self._anchor = None
        self._net_sign = 0
        self._corridor_target = None

    def _update_anchor(self, positions):
        positions = positions or []
        net = sum((1.0 if pos.side == Side.BUY else -1.0) * pos.qty
                  for pos in positions)
        cur = 1 if net > 0 else (-1 if net < 0 else 0)
        if cur == 0:
            self._anchor = None
        elif self._net_sign == 0 or cur != self._net_sign:
            first = min(positions, key=lambda pos: pos.entry_time)
            self._anchor = first.entry_price
        # cur == self._net_sign (добор/удержание) → якорь не трогаем
        self._net_sign = cur
```

В `_emit`, сразу после строки `feat = {}`, вставить вызов:

```python
        self._update_anchor(state.positions)
```

- [ ] **Step 4: Запустить — убедиться, что проходит**

Run: `python -m pytest tests/test_echolocation.py -v`
Expected: PASS (6 тестов якоря).

- [ ] **Step 5: Регрессия экстрактора (старый Блок D ещё на месте)**

Run: `python -m pytest tests/test_features_extractor.py -v`
Expected: PASS — добавление `_update_anchor` не меняет вектор.

- [ ] **Step 6: Коммит**

```bash
git add engine/features/extractor.py tests/test_echolocation.py
git commit -m "feat(features): anchor lifecycle (latch/flip/reset) for echolocation"
```

---

## Task 3: Блок D′ — эхолокация (заменяет D1–D10)

**Files:**
- Modify: `engine/features/extractor.py` (`_stack_names`, `_single_names`, Блок D в `_emit`)
- Test: `tests/test_echolocation.py` (добавить тесты признаков), `tests/test_features_extractor.py` (размерности + диапазоны)

- [ ] **Step 1: Дописать тесты признаков в `tests/test_echolocation.py`**

Добавить в конец файла:

```python
# --- признаки эхолокации --------------------------------------------------

def test_search_mode_corridor_zero():
    fx, bars = _make_fx()
    vec, idx = _step(fx, bars, 100.0, [], [_lv(102.0), _lv(98.0)])
    assert fx.anchor is None
    assert vec[idx["corridor_pos"]] == 0.0


def test_wall_dist_nearest_above_is_positive():
    fx, bars = _make_fx()
    # сверху ближе (101, дист 1) чем снизу (97, дист 3) → знак +
    vec, idx = _step(fx, bars, 100.0, [], [_lv(101.0), _lv(97.0)])
    assert vec[idx["wall_dist"]] > 0


def test_wall_dist_nearest_below_is_negative():
    fx, bars = _make_fx()
    # снизу ближе (99) чем сверху (105) → знак −
    vec, idx = _step(fx, bars, 100.0, [], [_lv(105.0), _lv(99.0)])
    assert vec[idx["wall_dist"]] < 0


def test_corridor_pos_progress_to_wall():
    fx, bars = _make_fx()
    pos = [_pos(100.0, entry_time=0)]
    lv = [_lv(110.0)]                       # стена-цель сверху на +10
    seq = []
    for price in (100.0, 105.0, 110.0, 115.0):
        vec, idx = _step(fx, bars, price, pos, lv)
        seq.append(round(float(vec[idx["corridor_pos"]]), 6))
    assert fx.anchor == 100.0
    assert seq == [0.0, 0.5, 1.0, 1.5]      # 1.5 = clamp Cc (пробой)


def test_corridor_pos_negative_below_anchor():
    fx, bars = _make_fx()
    vec, idx = _step(fx, bars, 95.0, [_pos(100.0, entry_time=0)], [_lv(90.0)])
    assert round(float(vec[idx["corridor_pos"]]), 6) == -0.5


def test_corridor_atr_fallback_no_wall():
    fx, bars = _make_fx()
    # якорь 100, стен сверху нет (только снизу), цена 105; ATR=2, K=5 → 5/(5*2)=0.5
    vec, idx = _step(fx, bars, 105.0, [_pos(100.0, entry_time=0)], [_lv(90.0)])
    assert round(float(vec[idx["corridor_pos"]]), 6) == 0.5


def test_reach_far_wall_up_and_empty():
    fx, bars = _make_fx()
    # дальняя стена сверху = 108 → |1-100/108|=0.074..., /0.15
    vec, idx = _step(fx, bars, 100.0, [], [_lv(102.0), _lv(108.0)])
    assert vec[idx["reach_up"]] > 0
    assert vec[idx["reach_dn"]] == 0.0     # снизу стен нет


def test_echo_near_dominates_far():
    near_fx, bars = _make_fx()
    v_near, idx = _step(near_fx, bars, 100.0, [], [_lv(101.0, strength=1.0)])
    far_fx, _ = _make_fx()
    v_far, _ = _step(far_fx, bars, 100.0, [], [_lv(110.0, strength=1.0)])
    assert v_near[idx["echo_up"]] > v_far[idx["echo_up"]]


def test_no_levels_all_neutral():
    fx, bars = _make_fx()
    vec, idx = _step(fx, bars, 100.0, [], [])
    for name in ("wall_dist", "wall_str", "reach_up", "reach_dn",
                 "echo_up", "echo_dn", "corridor_pos"):
        assert vec[idx[name]] == 0.0
```

- [ ] **Step 2: Запустить новые тесты — убедиться, что падают**

Run: `python -m pytest tests/test_echolocation.py -k "search_mode or wall_dist or corridor or reach or echo or neutral" -v`
Expected: FAIL — `KeyError: 'wall_dist'` (имена ещё старые).

- [ ] **Step 3: Заменить имена признаков**

В `engine/features/extractor.py` заменить блок `self._stack_names = (...)`:

```python
        self._stack_names = (
            ["rsi_c"]
            + [f"ret_{h}" for h in c.ret_horizons]
            + ["slope", "rvol",
               "wall_dist", "corridor_pos",
               "pos_side", "pos_upnl_atr", "pos_bars"]
        )
```

и заменить `self._single_names = [...]`:

```python
        self._single_names = [
            "vol_trend", "atr_pct", "atr_expand",
            "wall_str", "reach_up", "reach_dn", "echo_up", "echo_dn",
            "ch_slope", "ch_width", "ch_pos", "ch_flag",
        ]
```

- [ ] **Step 4: Заменить тело Блока D в `_emit` на эхолокацию**

Удалить весь старый Блок D (от `# --- Блок D: уровни ---` до строки `feat["dn2_str"] = s_norm(dn2)` включительно) и вставить:

```python
        # --- Блок D′: эхолокация уровней (Спек №3.1) ---
        a = self._anchor if self._anchor is not None else p
        levels = list(view.levels) if view is not None and view.levels else []
        max_str = max((lv.strength for lv in levels), default=0.0)

        def s_norm(lv):
            return lv.strength / max_str if (lv is not None and max_str > 0) else 0.0

        ups = sorted((lv for lv in levels if lv.price > a), key=lambda lv: lv.price)
        dns = sorted((lv for lv in levels if lv.price < a), key=lambda lv: -lv.price)
        U1 = ups[0] if ups else None        # ближайшая сверху
        D1 = dns[0] if dns else None        # ближайшая снизу
        Uf = ups[-1] if ups else None       # дальняя сверху
        Df = dns[-1] if dns else None       # дальняя снизу

        W = cfg.wall_dist_clamp_pct
        Rp = cfg.reach_clamp_pct
        Ec = cfg.echo_clamp
        Cc = cfg.corridor_clamp
        K = cfg.corridor_atr_k

        # D1 wall_dist / D2 wall_str — 2 кандидата, ближайший по модулю
        s_up = (1.0 - a / U1.price) if U1 is not None else None
        s_dn = (1.0 - a / D1.price) if D1 is not None else None
        cands = [(s, lv) for s, lv in ((s_up, U1), (s_dn, D1)) if s is not None]
        if cands:
            s_star, near_lv = min(cands, key=lambda t: abs(t[0]))
        else:
            s_star, near_lv = 0.0, None
        feat["wall_dist"] = _clamp(s_star, -W, W) / W
        feat["wall_str"] = s_norm(near_lv)

        # D3/D4 reach — дистанция до дальней стены каждой стороны
        feat["reach_up"] = _clamp(abs(1.0 - a / Uf.price), 0.0, Rp) / Rp if Uf else 0.0
        feat["reach_dn"] = _clamp(abs(1.0 - a / Df.price), 0.0, Rp) / Rp if Df else 0.0

        # D5/D6 echo — суммарная сила, взвешенная по ATR-дистанции
        def _echo(side, sign):
            if atr_v <= 0 or not side:
                return 0.0
            tot = sum(s_norm(lv) / (1.0 + sign * (lv.price - a) / atr_v) for lv in side)
            return _clamp(tot, 0.0, Ec) / Ec
        feat["echo_up"] = _echo(ups, 1.0)
        feat["echo_dn"] = _echo(dns, -1.0)

        # D7 corridor_pos — свежий прогресс текущей цены p от якоря к брекет-стене
        d = p - a
        target = None
        if d > 0:
            if U1 is not None:
                denom, target = U1.price - a, U1.price
            else:
                denom = K * atr_v
            feat["corridor_pos"] = _clamp(d / denom, 0.0, Cc) if denom > 0 else 0.0
        elif d < 0:
            if D1 is not None:
                denom, target = a - D1.price, D1.price
            else:
                denom = K * atr_v
            feat["corridor_pos"] = _clamp(d / denom, -Cc, 0.0) if denom > 0 else 0.0
        else:
            feat["corridor_pos"] = 0.0
        self._corridor_target = target
```

- [ ] **Step 5: Запустить эхолокационные тесты — убедиться, что проходят**

Run: `python -m pytest tests/test_echolocation.py -v`
Expected: PASS (все тесты якоря + признаков).

- [ ] **Step 6: Обновить размерности в `tests/test_features_extractor.py`**

Заменить три теста:

```python
def test_default_shape_and_no_exposure():
    fx, vec = _drive(FeatureConfig(), with_view=True, with_pos=True)
    assert vec.shape == (23,)
    assert fx.dim == 23
    assert len(fx.names) == 23
    assert "pos_exposure" not in fx.names


def test_include_exposure_adds_feature():
    fx, vec = _drive(FeatureConfig(include_exposure=True), with_view=True, with_pos=True)
    assert vec.shape == (24,)
    assert fx.dim == 24
    assert "pos_exposure" in fx.names


def test_stack_n_changes_dim():
    fx, vec = _drive(FeatureConfig(stack_n=5), with_view=True, with_pos=True)
    assert fx.dim == 11 * 5 + 12
    assert vec.shape == (67,)
    assert len(fx.names) == 67
```

- [ ] **Step 7: Обновить `test_ranges_within_bounds` под `corridor_pos`**

`corridor_pos` живёт в `[−Cc, Cc]` (по умолчанию ±1.5), остальные — в `[−1, 1]`. Заменить тело теста:

```python
def test_ranges_within_bounds():
    cfg = FeatureConfig()
    fx2 = FeatureExtractor(cfg)
    bars = _bars(40)
    cc_idx = None
    for i in range(40):
        closed = bars[:i + 1]
        price = closed[-1].close
        st = MarketState(now=closed[-1].close_time, price=price, closed_5m=closed,
                         forming_5m=None, new_5m_closed=True,
                         positions=[_pos(price)], equity=1000.0, cash=0.0,
                         open_orders=[], fills=[])
        out = fx2.update(st, _view(price))
        if out is None:
            continue
        if cc_idx is None:
            cc_idx = [j for j, n in enumerate(fx2.names) if n == "corridor_pos"]
        cc = cfg.corridor_clamp
        for j, val in enumerate(out):
            lo, hi = (-cc, cc) if j in cc_idx else (-1.0, 1.0)
            assert lo - 1e-9 <= val <= hi + 1e-9
```

- [ ] **Step 8: Прогнать оба тест-файла**

Run: `python -m pytest tests/test_features_extractor.py tests/test_echolocation.py -v`
Expected: PASS (включая стационарность/причинность — они не завязаны на имена уровней).

- [ ] **Step 9: Полный прогон тестов**

Run: `python -m pytest -q`
Expected: PASS — ни один другой модуль не индексирует уровневые признаки (проверено: старые имена жили только в `extractor.py`).

- [ ] **Step 10: Коммит**

```bash
git add engine/features/extractor.py tests/test_features_extractor.py tests/test_echolocation.py
git commit -m "feat(features): replace level Block D with echolocation (Спек №3.1)"
```

---

## Task 4: Debug-оверлей якоря/коридора в визуализаторе

**Files:**
- Modify: `engine/viz_recorder.py:9-18` (стили), `engine/features/extractor.py` (метод `debug_overlays`), `examples/baseline_run.py:57-63`
- Test: `tests/test_echolocation.py` (тест `debug_overlays`)

- [ ] **Step 1: Тест на `debug_overlays`**

Добавить в `tests/test_echolocation.py`:

```python
# --- viz debug-оверлей ----------------------------------------------------

def test_debug_overlays_empty_when_flat():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [], [_lv(102.0)])
    assert fx.debug_overlays() == []


def test_debug_overlays_anchor_and_target_in_trade():
    fx, bars = _make_fx()
    _step(fx, bars, 105.0, [_pos(100.0, entry_time=0)], [_lv(110.0)])
    ov = fx.debug_overlays()
    kinds = {o["kind"] for o in ov}
    ys = {round(o["y"], 6) for o in ov}
    assert kinds == {"hline"}
    assert 100.0 in ys          # якорь
    assert 110.0 in ys          # стена-цель corridor_pos
    assert any(o["style"] == "anchor" for o in ov)
    assert any(o["style"] == "corridor" for o in ov)
```

- [ ] **Step 2: Запустить — убедиться, что падает**

Run: `python -m pytest tests/test_echolocation.py -k debug_overlays -v`
Expected: FAIL — `AttributeError: 'FeatureExtractor' object has no attribute 'debug_overlays'`.

- [ ] **Step 3: Добавить `debug_overlays` в `FeatureExtractor`**

В `engine/features/extractor.py` (рядом с `reset`):

```python
    def debug_overlays(self):
        """Оверлеи для реплея: якорь (⚓) + стена-цель corridor_pos. Пусто в поиске."""
        if self._anchor is None:
            return []
        ov = [{"kind": "hline", "panel": "price", "y": self._anchor,
               "label": "⚓ ЯКОРЬ", "style": "anchor"}]
        if self._corridor_target is not None:
            ov.append({"kind": "hline", "panel": "price", "y": self._corridor_target,
                       "label": "СТЕНА", "style": "corridor"})
        return ov
```

- [ ] **Step 4: Запустить — убедиться, что проходит**

Run: `python -m pytest tests/test_echolocation.py -k debug_overlays -v`
Expected: PASS (2 теста).

- [ ] **Step 5: Зарегистрировать стили в `VizRecorder`**

В `engine/viz_recorder.py`, в словарь `_DEFAULT_STYLES` (после `"sell_limit": ...`) добавить:

```python
    "anchor":      {"color": "#a371f7", "width": 2,   "dash": "solid"},
    "corridor":    {"color": "#a371f7", "width": 1,   "dash": "dot"},
```

- [ ] **Step 6: Подмешать оверлеи в `baseline_run.py`**

В `examples/baseline_run.py` заменить блок (строки ~57–63):

```python
        if view is not None:
            if fx.update(state, view) is not None:    # санити: фичевый слой жив
                feats_emitted += 1
            overlays = view.to_overlays(state.now - span_ms, state.now)
            overlays += fx.debug_overlays()           # ⚓ якорь + стена-цель
        else:
            overlays = []
        rec.capture(state, stop=strat.viz_stop, target=strat.viz_target, extra=overlays)
```

- [ ] **Step 7: Smoke-прогон раннера (если есть данные)**

Run: `python -m examples.baseline_run 2 0`
Expected: печатает сводку и пишет `runs/baseline_real.json` без ошибок. Если CSV-данных нет локально — шаг пропустить (раннер не покрыт тестами), отметить пропуск.

- [ ] **Step 8: Полный прогон тестов**

Run: `python -m pytest -q`
Expected: PASS.

- [ ] **Step 9: Коммит**

```bash
git add engine/features/extractor.py engine/viz_recorder.py examples/baseline_run.py tests/test_echolocation.py
git commit -m "feat(viz): anchor/corridor debug overlay for echolocation"
```

---

## Self-review (выполнено при написании плана)

**Покрытие спека:**
- §3 якорь (поиск/сделка, deление по `a`) → Task 2 + Task 3 (`a = self._anchor or p`).
- §3.1 жизненный цикл (latch/freeze/re-latch/auto-reset/reset) → Task 2 тесты + `_update_anchor`/`reset`.
- §4 D1–D7 формулы → Task 3 (тело Блока D′ + тесты на каждый признак).
- §4.1 граничные случаи (пустые стороны, нет уровней, ATR=0) → Task 3 (`test_no_levels_all_neutral`, `reach_dn==0`, гард `atr_v<=0`).
- §5 размерность 23/24/67 → Task 3 (обновлённые shape-тесты).
- §6 viz-оверлей → Task 4.
- §7 конфиг (5 новых полей, удаление `level_k`/`prox_scale_atr`) → Task 1.
- §8 тесты → новый `tests/test_echolocation.py` + правки `test_features_*`.

**Плейсхолдеры:** нет — все шаги содержат полный код/команды.

**Согласованность типов/имён:** `_anchor`/`_net_sign`/`_corridor_target`, `anchor`, `reset`, `_update_anchor`, `debug_overlays`, имена признаков `wall_dist/wall_str/reach_up/reach_dn/echo_up/echo_dn/corridor_pos` — единообразны во всех тасках. `corridor_pos` ∈ [−Cc, Cc] согласован между реализацией (Task 3 Step 4) и тестом диапазонов (Task 3 Step 7).

**Известное замечание:** Task 4 Step 7 (smoke раннера) не покрыт автотестом и зависит от наличия CSV — помечен как пропускаемый.
