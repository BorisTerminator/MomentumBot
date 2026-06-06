# Causal Levels (Спек №2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a causal support/resistance + channel detector that, at each 5m close, returns one `Formation` (two boundary lines) or `None`, using only past bars.

**Architecture:** A new `engine/levels/` subpackage layered above the Спек №1 engine. Confirmed swings (fractal N + ATR filter) feed a RANSAC most-touched line fit; independent support/resistance lines are assembled into a classified `Formation`; a composite break detector with role-flip continuity and a 1..30-day lookback ladder are orchestrated by `LevelDetector`. The engine itself is untouched; the detector reads `MarketState` and outputs overlays consumable by the replay visualizer.

**Tech Stack:** Python 3.12 + pytest. Pure-Python, deterministic, synthetic-series tests (same style as Спек №1). No new dependencies.

**Spec:** [docs/superpowers/specs/2026-06-06-causal-levels-design.md](../specs/2026-06-06-causal-levels-design.md)

---

## File Structure

- Create: `engine/levels/__init__.py` — empty package marker.
- Create: `engine/levels/config.py` — `LevelConfig` dataclass (all hyperparameters).
- Create: `engine/levels/types.py` — `SwingKind`, `Swing`, `Line`, `FormationType`, `Formation`.
- Create: `engine/levels/indicators.py` — `atr()`, `volume_sma()` (causal).
- Create: `engine/levels/swings.py` — `find_swings()` (fractal N + ATR prominence).
- Create: `engine/levels/lines.py` — `best_line()` (RANSAC most-touched fit + seeds).
- Create: `engine/levels/formation.py` — `build_formation()`, classification, `Formation.to_overlays()`.
- Create: `engine/levels/breaks.py` — `BreakState` machine, `flip_role()`.
- Create: `engine/levels/detector.py` — `LevelDetector.update(state)` orchestrator.
- Create: `tests/test_levels_indicators.py`, `tests/test_levels_swings.py`, `tests/test_levels_lines.py`, `tests/test_levels_formation.py`, `tests/test_levels_breaks.py`, `tests/test_levels_detector.py`.
- Modify: none in `engine/` core.

**Shared types (defined in Task 1, referenced everywhere):**
- `Swing(time:int, price:float, kind:SwingKind, confirmed_at:int)` — `SwingKind` is `HIGH`/`LOW`.
- `Line(t0:int, p0:float, t1:int, p1:float, touches:int=0, members:tuple=())` with `value_at(t:int)->float` (linear inter/extrapolation; horizontal when `p0==p1`).
- `FormationType` enum: `RANGE, ASCENDING, DESCENDING, CONTRACTING, NONE`.
- `Formation(type, support, resistance, window_days, touches_support, touches_resistance, confidence, created_at, broken, broken_at, inner_lines)` with `to_overlays()`.

**Bar fields used** (from `engine/state.py:Bar`): `open_time, open, high, low, close, volume, close_time`.

---

## Task 1: Config + core types

**Files:**
- Create: `engine/levels/__init__.py`, `engine/levels/config.py`, `engine/levels/types.py`
- Test: `tests/test_levels_formation.py` (only the type-level tests here)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_formation.py
from engine.levels.config import LevelConfig
from engine.levels.types import (
    Swing, SwingKind, Line, Formation, FormationType,
)


def test_levelconfig_defaults():
    c = LevelConfig()
    assert c.swing_n == 3
    assert c.ladder_days == [1, 2, 3, 7, 14, 30]
    assert c.tol_atr_mult == 0.5
    assert c.break_require_volume is True


def test_line_value_at_sloped():
    # line from (t=0, p=10) to (t=10, p=20): slope 1 per unit time
    ln = Line(t0=0, p0=10.0, t1=10, p1=20.0)
    assert ln.value_at(0) == 10.0
    assert ln.value_at(5) == 15.0
    assert ln.value_at(20) == 30.0      # extrapolates


def test_line_value_at_horizontal():
    ln = Line(t0=0, p0=10.0, t1=10, p1=10.0)
    assert ln.value_at(7) == 10.0


def test_swing_and_formation_construct():
    s = Swing(time=100, price=1.0, kind=SwingKind.HIGH, confirmed_at=300)
    assert s.kind is SwingKind.HIGH
    f = Formation(type=FormationType.NONE, support=None, resistance=None,
                  window_days=0, touches_support=0, touches_resistance=0,
                  confidence=0.0, created_at=0, broken=False, broken_at=None,
                  inner_lines=[])
    assert f.type is FormationType.NONE and f.inner_lines == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_formation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.levels'`

- [ ] **Step 3: Write minimal implementation**

```python
# engine/levels/__init__.py
```
(empty file)

```python
# engine/levels/config.py
from dataclasses import dataclass, field


@dataclass
class LevelConfig:
    swing_n: int = 3                       # баров слева/справа для свинга
    atr_period: int = 14
    swing_atr_mult: float = 0.5            # мин. проминентность свинга в ATR
    tol_atr_mult: float = 0.5             # полоса касания tol = k*ATR
    min_touches: int = 3                   # мин. касаний на границу
    ladder_days: list = field(default_factory=lambda: [1, 2, 3, 7, 14, 30])
    buffer_days: int = 30
    flat_slope_atr: float = 0.05           # порог "плоско" (ATR/бар)
    require_containment: bool = True
    break_vol_mult: float = 1.5
    vol_sma_period: int = 20
    break_confirm_bars: int = 5
    break_require_volume: bool = True
    break_require_persistence: bool = True
    retired_ttl_bars: int = 288            # срок жизни отставного уровня (1 день)
    bars_per_day: int = 288                # 5m-баров в дне
```

```python
# engine/levels/types.py
from dataclasses import dataclass, field
from enum import Enum


class SwingKind(Enum):
    HIGH = "high"
    LOW = "low"


class FormationType(Enum):
    RANGE = "range"
    ASCENDING = "ascending"
    DESCENDING = "descending"
    CONTRACTING = "contracting"
    NONE = "none"


@dataclass
class Swing:
    time: int
    price: float
    kind: SwingKind
    confirmed_at: int


@dataclass
class Line:
    t0: int
    p0: float
    t1: int
    p1: float
    touches: int = 0
    members: tuple = ()

    def value_at(self, t: int) -> float:
        if self.t1 == self.t0:
            return self.p0
        slope = (self.p1 - self.p0) / (self.t1 - self.t0)
        return self.p0 + slope * (t - self.t0)


@dataclass
class Formation:
    type: FormationType
    support: "Line | None"
    resistance: "Line | None"
    window_days: int
    touches_support: int
    touches_resistance: int
    confidence: float
    created_at: int
    broken: bool
    broken_at: "int | None"
    inner_lines: list = field(default_factory=list)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_formation.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/levels/__init__.py engine/levels/config.py engine/levels/types.py tests/test_levels_formation.py
git commit -m "feat(levels): LevelConfig and core types"
```

---

## Task 2: Causal indicators (ATR, volume SMA)

**Files:**
- Create: `engine/levels/indicators.py`
- Test: `tests/test_levels_indicators.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_indicators.py
from engine.state import Bar
from engine.levels.indicators import atr, volume_sma


def _bar(i, o, h, l, c, v=1.0):
    t = i * 300_000
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 299_999)


def test_atr_simple_true_range():
    # constant range of 2.0 each bar (no gaps) -> ATR == 2.0
    bars = [_bar(i, 10, 11, 9, 10) for i in range(10)]
    assert abs(atr(bars, period=5) - 2.0) < 1e-9


def test_atr_uses_only_past_not_future():
    bars = [_bar(i, 10, 11, 9, 10) for i in range(5)]
    # a huge future bar must not change ATR computed over the given slice
    a = atr(bars, period=3)
    bars_more = bars + [_bar(5, 10, 100, 0, 10)]
    assert atr(bars_more[:5], period=3) == a


def test_volume_sma():
    bars = [_bar(i, 10, 11, 9, 10, v=float(i)) for i in range(1, 6)]  # vols 1..5
    assert volume_sma(bars, period=5) == 3.0      # mean(1..5)
    assert volume_sma(bars, period=2) == 4.5      # mean(4,5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_indicators.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.levels.indicators'`

- [ ] **Step 3: Write minimal implementation**

```python
# engine/levels/indicators.py
"""Причинные индикаторы по 5m-барам: считают только по переданному прошлому."""


def atr(bars, period=14):
    """Average True Range по последним `period` барам (Wilder-упрощённо: среднее TR).

    TR = max(high-low, |high-prev_close|, |low-prev_close|).
    Возвращает 0.0, если баров недостаточно.
    """
    if len(bars) < 2:
        return 0.0
    trs = []
    for i in range(1, len(bars)):
        h, l = bars[i].high, bars[i].low
        pc = bars[i - 1].close
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    window = trs[-period:]
    if not window:
        return 0.0
    return sum(window) / len(window)


def volume_sma(bars, period=20):
    """Простое среднее объёма по последним `period` барам."""
    if not bars:
        return 0.0
    window = bars[-period:]
    return sum(b.volume for b in window) / len(window)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_indicators.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/levels/indicators.py tests/test_levels_indicators.py
git commit -m "feat(levels): causal ATR and volume SMA"
```

---

## Task 3: Swing detection (fractal N + ATR prominence)

**Files:**
- Create: `engine/levels/swings.py`
- Test: `tests/test_levels_swings.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_swings.py
from engine.state import Bar
from engine.levels.config import LevelConfig
from engine.levels.types import SwingKind
from engine.levels.swings import find_swings


def _bar(i, hi, lo):
    t = i * 300_000
    mid = (hi + lo) / 2
    return Bar(open_time=t, open=mid, high=hi, low=lo, close=mid, volume=1.0,
               close_time=t + 299_999)


def test_detects_swing_high_with_lag():
    # peak at index 3; N=2 means it is confirmed at index 5
    highs = [10, 11, 12, 15, 12, 11, 10, 9]
    bars = [_bar(i, h, h - 2) for i, h in enumerate(highs)]
    cfg = LevelConfig(swing_n=2, swing_atr_mult=0.0)
    sw = find_swings(bars, cfg)
    highs_found = [s for s in sw if s.kind == SwingKind.HIGH]
    assert any(s.time == 3 * 300_000 and s.price == 15 for s in highs_found)
    peak = next(s for s in highs_found if s.price == 15)
    assert peak.confirmed_at == 5 * 300_000 + 299_999   # close_time of bar 5


def test_no_swing_without_n_right_bars():
    # peak at the very end cannot be confirmed (no N bars to the right)
    highs = [10, 11, 12, 15]
    bars = [_bar(i, h, h - 2) for i, h in enumerate(highs)]
    cfg = LevelConfig(swing_n=2, swing_atr_mult=0.0)
    sw = find_swings(bars, cfg)
    assert all(s.price != 15 for s in sw)


def test_atr_prominence_filters_noise():
    # tiny 0.1 wiggles should be filtered when swing_atr_mult is high
    highs = [10.0, 10.1, 10.0, 10.1, 10.0, 10.1, 10.0]
    bars = [_bar(i, h, h - 2) for i, h in enumerate(highs)]
    cfg = LevelConfig(swing_n=1, swing_atr_mult=1.0, atr_period=5)
    sw = find_swings(bars, cfg)
    assert sw == []        # nothing prominent enough
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_swings.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.levels.swings'`

- [ ] **Step 3: Write minimal implementation**

```python
# engine/levels/swings.py
"""Подтверждённые свинги: фрактал N + фильтр проминентности по ATR."""
from engine.levels.indicators import atr
from engine.levels.types import Swing, SwingKind


def find_swings(bars, cfg):
    """Свинги, подтверждённые к концу `bars` (только прошлое).

    Свинг-хай в баре i: high[i] строго выше high у N баров слева и справа.
    Подтверждается close_time бара i+N. ATR-фильтр: высота над соседними
    минимумами в окне >= swing_atr_mult * ATR.
    """
    n = cfg.swing_n
    out = []
    a = atr(bars, cfg.atr_period)
    min_prom = cfg.swing_atr_mult * a
    for i in range(n, len(bars) - n):
        left = bars[i - n:i]
        right = bars[i + 1:i + 1 + n]
        hi = bars[i].high
        lo = bars[i].low
        neigh = left + right
        if all(hi > b.high for b in neigh):
            local_low = min(b.low for b in neigh)
            if hi - local_low >= min_prom:
                out.append(Swing(time=bars[i].open_time, price=hi,
                                 kind=SwingKind.HIGH,
                                 confirmed_at=bars[i + n].close_time))
        if all(lo < b.low for b in neigh):
            local_high = max(b.high for b in neigh)
            if local_high - lo >= min_prom:
                out.append(Swing(time=bars[i].open_time, price=lo,
                                 kind=SwingKind.LOW,
                                 confirmed_at=bars[i + n].close_time))
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_swings.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/levels/swings.py tests/test_levels_swings.py
git commit -m "feat(levels): confirmed swing detection with ATR prominence"
```

---

## Task 4: RANSAC most-touched line fit

**Files:**
- Create: `engine/levels/lines.py`
- Test: `tests/test_levels_lines.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_lines.py
from engine.levels.types import Swing, SwingKind, Line
from engine.levels.lines import best_line


def _sw(t, p):
    return Swing(time=t, price=p, kind=SwingKind.LOW, confirmed_at=t)


def test_picks_line_through_most_touches_ignoring_outlier():
    # 4 points on a flat line at price 10, one outlier far below
    pts = [_sw(0, 10.0), _sw(1, 10.0), _sw(2, 10.0), _sw(3, 10.0), _sw(4, 2.0)]
    ln = best_line(pts, tol=0.2)
    assert ln is not None
    assert ln.touches == 4                 # the outlier is not counted
    assert abs(ln.value_at(10) - 10.0) < 1e-9


def test_sloped_line_touch_count():
    # points on y = x exactly (slope 1)
    pts = [_sw(i, float(i)) for i in range(5)]
    ln = best_line(pts, tol=0.1)
    assert ln.touches == 5
    assert abs(ln.value_at(10) - 10.0) < 1e-9


def test_seed_lines_considered_as_candidates():
    # only two points (can't out-vote), but a seed line matches all of them
    pts = [_sw(0, 5.0), _sw(4, 5.0)]
    seed = Line(t0=0, p0=5.0, t1=1, p1=5.0)
    ln = best_line(pts, tol=0.1, seeds=[seed])
    assert ln.touches == 2


def test_returns_none_with_fewer_than_two_points():
    assert best_line([_sw(0, 10.0)], tol=0.2) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_lines.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.levels.lines'`

- [ ] **Step 3: Write minimal implementation**

```python
# engine/levels/lines.py
"""RANSAC-стиль фит: линия с максимумом касаний свингов в полосе +/-tol."""
from engine.levels.types import Line


def _line_through(a, b):
    return Line(t0=a.time, p0=a.price, t1=b.time, p1=b.price)


def _score(line, points, tol):
    members = tuple(p for p in points if abs(p.price - line.value_at(p.time)) <= tol)
    resid = sum(abs(p.price - line.value_at(p.time)) for p in members)
    return len(members), resid, members


def best_line(points, tol, seeds=()):
    """Перебор пар точек (+ опц. seeds) -> кандидат с максимумом касаний.

    Тай-брейки (детерминизм): больше касаний, затем меньше сумма отклонений,
    затем более поздняя опора t0. Возвращает None, если точек < 2.
    """
    if len(points) < 2:
        return None
    candidates = list(seeds)
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if points[i].time == points[j].time:
                continue
            candidates.append(_line_through(points[i], points[j]))

    best = None
    best_key = None
    for cand in candidates:
        touches, resid, members = _score(cand, points, tol)
        if touches < 2:
            continue
        key = (touches, -resid, cand.t0)
        if best_key is None or key > best_key:
            best_key = key
            best = Line(t0=cand.t0, p0=cand.p0, t1=cand.t1, p1=cand.p1,
                        touches=touches, members=members)
    return best
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_lines.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/levels/lines.py tests/test_levels_lines.py
git commit -m "feat(levels): RANSAC most-touched line fit with seeds"
```

---

## Task 5: Formation build + classification + overlays

**Files:**
- Create: `engine/levels/formation.py`
- Test: `tests/test_levels_formation.py` (append)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_formation.py  (append)
from engine.levels.types import Swing, SwingKind
from engine.levels.formation import build_formation


def _hi(t, p):
    return Swing(time=t, price=p, kind=SwingKind.HIGH, confirmed_at=t)


def _lo(t, p):
    return Swing(time=t, price=p, kind=SwingKind.LOW, confirmed_at=t)


def test_build_range_formation():
    # flat resistance ~20, flat support ~10, 3 touches each
    highs = [_hi(i * 300_000, 20.0) for i in range(0, 3)]
    lows = [_lo(i * 300_000, 10.0) for i in range(0, 3)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.05, min_touches=3, window_days=1,
                        now=10 * 300_000, price=15.0)
    assert f.type is FormationType.RANGE
    assert f.touches_support == 3 and f.touches_resistance == 3


def test_build_ascending_channel():
    highs = [_hi(i * 300_000, 20.0 + i) for i in range(0, 4)]
    lows = [_lo(i * 300_000, 10.0 + i) for i in range(0, 4)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.001, min_touches=3, window_days=1,
                        now=4 * 300_000, price=16.0)
    assert f.type is FormationType.ASCENDING


def test_none_when_insufficient_touches():
    highs = [_hi(0, 20.0), _hi(300_000, 20.0)]   # only 2 touches
    lows = [_lo(0, 10.0), _lo(300_000, 10.0)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.05, min_touches=3, window_days=1,
                        now=300_000, price=15.0)
    assert f.type is FormationType.NONE


def test_to_overlays_emits_two_polylines():
    highs = [_hi(i * 300_000, 20.0) for i in range(0, 3)]
    lows = [_lo(i * 300_000, 10.0) for i in range(0, 3)]
    f = build_formation(highs, lows, atr_value=1.0, tol=0.3,
                        flat_slope_atr=0.05, min_touches=3, window_days=1,
                        now=10 * 300_000, price=15.0)
    ov = f.to_overlays(0, 10 * 300_000)
    kinds = [o["kind"] for o in ov]
    assert kinds.count("polyline") == 2
    # endpoints are [time, price] spanning the requested range
    res = next(o for o in ov if o["style"] == "sell_limit")
    assert res["points"][0][0] == 0 and res["points"][1][0] == 10 * 300_000
    assert abs(res["points"][0][1] - 20.0) < 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_formation.py -k "build or none_when or overlays" -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.levels.formation'`

- [ ] **Step 3: Write minimal implementation**

First add `to_overlays` to `Formation` in `engine/levels/types.py` (append method to the dataclass):

```python
# engine/levels/types.py  — add inside the Formation class
    def to_overlays(self, t_from, t_to):
        """Две polyline-границы в координатах ВРЕМЕНИ (мс): эндпойнты на
        [t_from, t_to] через value_at. Визуализатор сам маппит время -> X."""
        out = []
        for line, style in ((self.support, "buy_limit"),
                            (self.resistance, "sell_limit")):
            if line is None:
                continue
            out.append({
                "kind": "polyline", "panel": "price", "style": style,
                "points": [[t_from, line.value_at(t_from)],
                           [t_to, line.value_at(t_to)]],
            })
        return out
```

Then the builder:

```python
# engine/levels/formation.py
"""Сборка формации из независимых границ + классификация по двум наклонам."""
from engine.levels.lines import best_line
from engine.levels.types import Formation, FormationType, Line


def _slope_per_bar(line: "Line") -> float:
    if line is None or line.t1 == line.t0:
        return 0.0
    return (line.p1 - line.p0) / (line.t1 - line.t0) * 300_000


def _classify(support, resistance, atr_value, flat_slope_atr):
    if support is None or resistance is None:
        return FormationType.NONE
    unit = atr_value if atr_value > 0 else 1.0
    s = _slope_per_bar(support) / unit
    r = _slope_per_bar(resistance) / unit
    flat = flat_slope_atr
    s_up, s_dn = s > flat, s < -flat
    r_up, r_dn = r > flat, r < -flat
    s_flat = not s_up and not s_dn
    r_flat = not r_up and not r_dn
    if s_flat and r_flat:
        return FormationType.RANGE
    if (s_up or s_flat) and (r_up or r_flat) and (s_up or r_up):
        return FormationType.ASCENDING
    if (s_dn or s_flat) and (r_dn or r_flat) and (s_dn or r_dn):
        return FormationType.DESCENDING
    if r_dn and s_up:
        return FormationType.CONTRACTING
    return FormationType.NONE


def build_formation(highs, lows, atr_value, tol, flat_slope_atr, min_touches,
                    window_days, now, price, seeds_high=(), seeds_low=(),
                    require_containment=True):
    """highs/lows — подтверждённые свинги; возвращает Formation (или NONE-тип)."""
    resistance = best_line(list(highs), tol, seeds=seeds_high)
    support = best_line(list(lows), tol, seeds=seeds_low)

    none = Formation(type=FormationType.NONE, support=None, resistance=None,
                     window_days=window_days, touches_support=0,
                     touches_resistance=0, confidence=0.0, created_at=now,
                     broken=False, broken_at=None, inner_lines=[])
    if support is None or resistance is None:
        return none
    if support.touches < min_touches or resistance.touches < min_touches:
        return none
    # containment: price between the two boundaries at `now`
    if require_containment:
        s_now, r_now = support.value_at(now), resistance.value_at(now)
        lo_b, hi_b = min(s_now, r_now), max(s_now, r_now)
        if not (lo_b <= price <= hi_b):
            return none

    ftype = _classify(support, resistance, atr_value, flat_slope_atr)
    if ftype is FormationType.NONE:
        return none
    conf = float(support.touches + resistance.touches)
    return Formation(type=ftype, support=support, resistance=resistance,
                     window_days=window_days, touches_support=support.touches,
                     touches_resistance=resistance.touches, confidence=conf,
                     created_at=now, broken=False, broken_at=None,
                     inner_lines=[])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_formation.py -v`
Expected: PASS (all formation tests green)

- [ ] **Step 5: Commit**

```bash
git add engine/levels/formation.py engine/levels/types.py tests/test_levels_formation.py
git commit -m "feat(levels): formation build, classification, overlays"
```

---

## Task 6: Composite break detector + role flip

**Files:**
- Create: `engine/levels/breaks.py`
- Test: `tests/test_levels_breaks.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_breaks.py
from engine.state import Bar
from engine.levels.config import LevelConfig
from engine.levels.types import Line, Swing, SwingKind
from engine.levels.breaks import BreakState, flip_role


def _bar(i, c, hi=None, lo=None, v=1.0):
    t = i * 300_000
    hi = c + 1 if hi is None else hi
    lo = c - 1 if lo is None else lo
    return Bar(open_time=t, open=c, high=hi, low=lo, close=c, volume=v,
               close_time=t + 299_999)


def _resistance_at(p):
    return Line(t0=0, p0=p, t1=300_000, p1=p)     # flat resistance at p


def test_wick_through_resistance_is_not_a_break():
    res = _resistance_at(20.0)
    bs = BreakState(LevelConfig(break_require_volume=False))
    # close stays at 19 (inside), high pokes to 21
    broken = bs.update(_bar(0, 19.0, hi=21.0), resistance=res, support=None,
                       tol=0.3, vol_sma=1.0)
    assert broken is False


def test_close_beyond_with_persistence_breaks():
    res = _resistance_at(20.0)
    cfg = LevelConfig(break_require_volume=False, break_confirm_bars=3)
    bs = BreakState(cfg)
    # 3 consecutive closes above 20 + tol -> break confirmed on the 3rd
    r1 = bs.update(_bar(0, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    r2 = bs.update(_bar(1, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    r3 = bs.update(_bar(2, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    assert (r1, r2) == (False, False)
    assert r3 is True


def test_return_inside_cancels_pending():
    res = _resistance_at(20.0)
    cfg = LevelConfig(break_require_volume=False, break_confirm_bars=3)
    bs = BreakState(cfg)
    bs.update(_bar(0, 21.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    back = bs.update(_bar(1, 19.0), resistance=res, support=None, tol=0.3, vol_sma=1.0)
    assert back is False
    assert bs.pending is None         # reset


def test_volume_required_blocks_break_without_volume():
    res = _resistance_at(20.0)
    cfg = LevelConfig(break_require_volume=True, break_require_persistence=False,
                      break_vol_mult=1.5)
    bs = BreakState(cfg)
    # close beyond but volume below 1.5*sma -> no break
    weak = bs.update(_bar(0, 21.0, v=1.0), resistance=res, support=None,
                     tol=0.3, vol_sma=1.0)
    assert weak is False
    strong = bs.update(_bar(1, 21.0, v=2.0), resistance=res, support=None,
                       tol=0.3, vol_sma=1.0)
    assert strong is True


def test_flip_role_makes_support_into_resistance():
    sup = Line(t0=0, p0=10.0, t1=300_000, p1=10.0,
               members=(Swing(0, 10.0, SwingKind.LOW, 0),))
    retired = flip_role(sup, SwingKind.LOW)
    assert retired.kind is SwingKind.HIGH      # support -> resistance
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_breaks.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.levels.breaks'`

- [ ] **Step 3: Write minimal implementation**

```python
# engine/levels/breaks.py
"""Композитный детектор слома (машина состояний) + разворот роли границы."""
from dataclasses import dataclass

from engine.levels.types import Line, SwingKind


@dataclass
class RetiredLevel:
    line: Line
    kind: SwingKind          # роль ПОСЛЕ разворота (что линия теперь изображает)
    retired_at: int


def flip_role(line: Line, was_kind: SwingKind) -> RetiredLevel:
    new_kind = SwingKind.HIGH if was_kind == SwingKind.LOW else SwingKind.LOW
    return RetiredLevel(line=line, kind=new_kind, retired_at=line.t1)


class BreakState:
    """Отслеживает пробой активной формации по закрытиям 5m.

    pending = ('up'|'down', start_index, bars_seen, max_volume_ok). update()
    возвращает True ровно в тот бар, когда слом подтверждён.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.pending = None
        self._i = 0

    def _beyond(self, bar, resistance, support, tol):
        if resistance is not None and bar.close > resistance.value_at(bar.open_time) + tol:
            return "up"
        if support is not None and bar.close < support.value_at(bar.open_time) - tol:
            return "down"
        return None

    def update(self, bar, resistance, support, tol, vol_sma):
        cfg = self.cfg
        self._i += 1
        side = self._beyond(bar, resistance, support, tol)

        if side is None:
            self.pending = None
            return False

        vol_ok = (not cfg.break_require_volume) or \
            (bar.volume > cfg.break_vol_mult * vol_sma)

        if self.pending is None or self.pending[0] != side:
            self.pending = (side, 1, vol_ok)
        else:
            _, bars_seen, prev_vol = self.pending
            self.pending = (side, bars_seen + 1, prev_vol or vol_ok)

        _, bars_seen, any_vol = self.pending
        persistence_ok = (not cfg.break_require_persistence) or \
            (bars_seen >= cfg.break_confirm_bars)
        volume_ok = (not cfg.break_require_volume) or any_vol

        if persistence_ok and volume_ok:
            self.pending = None
            return True
        return False
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_breaks.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/levels/breaks.py tests/test_levels_breaks.py
git commit -m "feat(levels): composite break detector and role flip"
```

---

## Task 7: LevelDetector orchestrator

**Files:**
- Create: `engine/levels/detector.py`
- Test: `tests/test_levels_detector.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_detector.py
from engine.state import Bar, MarketState
from engine.levels.config import LevelConfig
from engine.levels.types import FormationType
from engine.levels.detector import LevelDetector


def _closed_bar(i, hi, lo, c=None, v=1.0):
    t = i * 300_000
    c = (hi + lo) / 2 if c is None else c
    return Bar(open_time=t, open=c, high=hi, low=lo, close=c, volume=v,
               close_time=t + 299_999)


def _state(now, price, new_closed, last_bar):
    # MarketState carrying only what the detector reads
    return MarketState(now=now, price=price, closed_5m=[last_bar],
                       forming_5m=None, new_5m_closed=new_closed,
                       positions=[], equity=0.0, cash=0.0,
                       open_orders=[], fills=[])


def _feed_range(det, n_cycles):
    """Oscillate between support 10 and resistance 20 to plant touches."""
    f = None
    i = 0
    for _ in range(n_cycles):
        for hi, lo, c in [(20.0, 18.0, 20.0), (15.0, 13.0, 14.0),
                          (12.0, 10.0, 10.0), (15.0, 13.0, 15.0)]:
            bar = _closed_bar(i, hi, lo, c)
            f = det.update(_state(bar.close_time, c, True, bar))
            i += 1
    return f


def test_detector_finds_range_then_holds():
    cfg = LevelConfig(swing_n=1, swing_atr_mult=0.0, min_touches=3,
                      tol_atr_mult=2.0, flat_slope_atr=0.2,
                      require_containment=False)
    det = LevelDetector(cfg)
    f = _feed_range(det, n_cycles=4)
    assert f is not None
    assert f.type in (FormationType.RANGE, FormationType.ASCENDING,
                      FormationType.DESCENDING, FormationType.CONTRACTING)


def test_returns_none_when_no_swings():
    cfg = LevelConfig(swing_n=2, swing_atr_mult=0.0, min_touches=3)
    det = LevelDetector(cfg)
    f = None
    for i in range(20):
        bar = _closed_bar(i, 10.0, 10.0, 10.0)   # dead flat, no swings
        f = det.update(_state(bar.close_time, 10.0, True, bar))
    assert f is None


def test_no_recompute_between_closes():
    cfg = LevelConfig(swing_n=1, swing_atr_mult=0.0, min_touches=3,
                      tol_atr_mult=2.0, require_containment=False)
    det = LevelDetector(cfg)
    _feed_range(det, n_cycles=4)
    before = det.current
    # a non-close step must return the same object, no rebuild
    last = _closed_bar(999, 15.0, 13.0, 15.0)
    same = det.update(_state(last.close_time, 15.0, False, last))
    assert same is before
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_detector.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.levels.detector'`

- [ ] **Step 3: Write minimal implementation**

```python
# engine/levels/detector.py
"""Оркестратор уровней: буфер истории, лестница окон, держим до слома."""
from collections import deque

from engine.levels.config import LevelConfig
from engine.levels.indicators import atr, volume_sma
from engine.levels.swings import find_swings
from engine.levels.formation import build_formation
from engine.levels.breaks import BreakState, flip_role
from engine.levels.types import SwingKind, FormationType


class LevelDetector:
    def __init__(self, cfg=None):
        self.cfg = cfg or LevelConfig()
        self._buf = deque(maxlen=self.cfg.buffer_days * self.cfg.bars_per_day)
        self.current = None
        self._break = BreakState(self.cfg)
        self._retired = []          # list[RetiredLevel]

    def update(self, state):
        if not state.new_5m_closed:
            return self.current
        if state.closed_5m:
            self._buf.append(state.closed_5m[-1])

        bars = list(self._buf)
        a = atr(bars, self.cfg.atr_period)
        tol = self.cfg.tol_atr_mult * a if a > 0 else 0.0
        vsma = volume_sma(bars, self.cfg.vol_sma_period)

        # 1. If we hold a formation, check for a break first.
        if self.current is not None and not self.current.broken:
            broke = self._break.update(
                bars[-1], self.current.resistance, self.current.support,
                tol, vsma)
            if broke:
                self._retire(self.current)
                self.current.broken = True
                self.current.broken_at = state.now
                self.current = None
            else:
                return self.current

        # 2. No active formation -> try to build via the lookback ladder.
        self.current = self._build(bars, a, tol, state)
        return self.current

    def _retire(self, formation):
        now = formation.broken_at or 0
        if formation.support is not None:
            self._retired.append(flip_role(formation.support, SwingKind.LOW))
        if formation.resistance is not None:
            self._retired.append(flip_role(formation.resistance, SwingKind.HIGH))
        self._prune_retired(now)

    def _prune_retired(self, now):
        ttl = self.cfg.retired_ttl_bars * 300_000
        self._retired = [r for r in self._retired if now - r.retired_at <= ttl]

    def _seed_lines(self):
        highs = [r.line for r in self._retired if r.kind == SwingKind.HIGH]
        lows = [r.line for r in self._retired if r.kind == SwingKind.LOW]
        return highs, lows

    def _build(self, bars, a, tol, state):
        if a <= 0:
            return None
        seeds_high, seeds_low = self._seed_lines()
        for days in self.cfg.ladder_days:
            window = bars[-days * self.cfg.bars_per_day:]
            if len(window) < 2 * self.cfg.swing_n + 1:
                continue
            swings = find_swings(window, self.cfg)
            highs = [s for s in swings if s.kind == SwingKind.HIGH]
            lows = [s for s in swings if s.kind == SwingKind.LOW]
            f = build_formation(
                highs, lows, atr_value=a, tol=tol,
                flat_slope_atr=self.cfg.flat_slope_atr,
                min_touches=self.cfg.min_touches, window_days=days,
                now=state.now, price=state.price,
                seeds_high=seeds_high, seeds_low=seeds_low,
                require_containment=self.cfg.require_containment)
            if f.type is not FormationType.NONE:
                self._break = BreakState(self.cfg)   # fresh state for new formation
                return f
        return None
```

Note: `require_containment` is passed through to `build_formation` (Task 5), so the config flag is live — when False, a formation is accepted even if the current price sits outside the two boundaries. The v2 default keeps it `True`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_detector.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/levels/detector.py tests/test_levels_detector.py
git commit -m "feat(levels): LevelDetector orchestrator with ladder and hold-until-break"
```

---

## Task 8: No-lookahead guarantee test

**Files:**
- Test: `tests/test_levels_detector.py` (append)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_detector.py  (append)
def test_no_lookahead_prefix_invariance():
    """Formation at bar t must not depend on bars after t."""
    cfg = LevelConfig(swing_n=1, swing_atr_mult=0.0, min_touches=3,
                      tol_atr_mult=2.0, require_containment=False)

    pattern = [(20.0, 18.0, 20.0), (15.0, 13.0, 14.0),
               (12.0, 10.0, 10.0), (15.0, 13.0, 15.0)]
    bars = [_closed_bar(i, *pattern[i % 4]) for i in range(40)]

    # Run A: feed all 40 bars, record formation type at bar index 24.
    detA = LevelDetector(cfg)
    typ_at_24 = None
    for i, b in enumerate(bars):
        f = detA.update(_state(b.close_time, b.close, True, b))
        if i == 24:
            typ_at_24 = f.type if f else None

    # Run B: feed only the prefix up to bar 24.
    detB = LevelDetector(cfg)
    typ_prefix = None
    for b in bars[:25]:
        f = detB.update(_state(b.close_time, b.close, True, b))
        typ_prefix = f.type if f else None

    assert typ_at_24 == typ_prefix
```

- [ ] **Step 2: Run test to verify it fails or passes**

Run: `python -m pytest tests/test_levels_detector.py::test_no_lookahead_prefix_invariance -v`
Expected: PASS (the design is causal; this test locks it in). If it FAILS, a lookahead leak exists — stop and fix the offending module before continuing.

- [ ] **Step 3: (only if the test failed) fix the leak**

If the test fails, the cause is almost always future bars entering a window. Verify `find_swings` never reads beyond `len(bars)-n` and `LevelDetector.update` appends only `state.closed_5m[-1]`. No code change is expected if Tasks 3 and 7 were followed.

- [ ] **Step 4: Re-run to confirm**

Run: `python -m pytest tests/test_levels_detector.py -v`
Expected: PASS (all detector tests green)

- [ ] **Step 5: Commit**

```bash
git add tests/test_levels_detector.py
git commit -m "test(levels): no-lookahead prefix-invariance guarantee"
```

---

## Task 9: Visualizer polyline rendering (time → X)

The replay visualizer (`viz/replay.js`) renders `hline`/`band`/`marker` but **not
`polyline`**, and its X-axis is the candle's absolute bar index, while levels emit
points in time (ms). This task adds a `polyline` renderer that maps each point's
time to the chart X via `bars_5m`. No JS test framework in the project (per the
visualizer spec) — verification is the manual check in Task 10.

**Files:**
- Modify: `viz/replay.js`

- [ ] **Step 1: Add a `timeToX` helper**

In `viz/replay.js`, add this function just above `function render() {`:

```javascript
// Map a bar time (ms) to the chart's numeric X (absolute bar index).
function timeToX(t) {
  const bars = DOC.bars_5m;
  if (bars.length === 0) return 0;
  if (t <= bars[0].t) return 0;
  for (let k = 0; k < bars.length - 1; k++) {
    if (t >= bars[k].t && t <= bars[k + 1].t) {
      return k + (t - bars[k].t) / (bars[k + 1].t - bars[k].t);
    }
  }
  // beyond the last closed bar: extrapolate at the trailing bar spacing
  const last = bars.length - 1;
  const span = bars.length > 1 ? bars[last].t - bars[last - 1].t : 300000;
  return last + (t - bars[last].t) / span;
}
```

- [ ] **Step 2: Add a `polyline` branch to the overlay loop**

In `viz/replay.js`, inside the `for (const o of f.overlays)` loop, add a branch
alongside the existing `hline`/`band`/`marker` cases:

```javascript
    } else if (o.kind === 'polyline') {
      const st = styleOf(o.style);
      traces.push({
        type: 'scatter', mode: 'lines',
        x: o.points.map(p => timeToX(p[0])),
        y: o.points.map(p => p[1]),
        line: { color: st.color, width: st.width, dash: st.dash },
        xaxis: 'x', yaxis: 'y', showlegend: false,
      });
```

(Insert it before the closing `}` of the loop, after the `marker` branch.)

- [ ] **Step 3: Syntax-check**

Run: `node --check viz/replay.js`
Expected: no output (exit 0). If `node` is unavailable, skip — Task 10 verifies visually.

- [ ] **Step 4: Commit**

```bash
git add viz/replay.js
git commit -m "feat(viz): render polyline overlays (time-to-X mapping)"
```

---

## Task 10: Demo — channels in the replay visualizer

**Files:**
- Create: `examples/levels_demo.py`
- Test: `tests/test_levels_detector.py` (append one integration test)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_levels_detector.py  (append)
def test_levels_demo_emits_overlays_into_recorder():
    from examples.levels_demo import build_demo
    doc = build_demo()
    # at least one frame carries polyline overlays from a formation
    has_polyline = any(o["kind"] == "polyline"
                       for f in doc["frames"] for o in f["overlays"])
    assert has_polyline
    assert len(doc["bars_5m"]) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_levels_detector.py -k levels_demo -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'examples.levels_demo'`

- [ ] **Step 3: Write minimal implementation**

```python
# examples/levels_demo.py
"""Демо: прогон с детектором уровней, формации пишутся в визуализатор.

Запуск: python -m examples.levels_demo   (из корня; создаёт runs/levels.json)
Затем: python viz/serve.py  и открыть ?file=../runs/levels.json
"""
from pathlib import Path

from engine.config import SimConfig
from engine.simulator import Simulator
from engine.state import Bar
from engine.viz_recorder import VizRecorder
from engine.levels.config import LevelConfig
from engine.levels.detector import LevelDetector


def _bars():
    """~6 часов 5m: диапазон 0.10–0.11, затем пробой вверх в канал."""
    rows = []
    # 30 баров: колебания в диапазоне 0.10..0.11
    pat = [0.110, 0.104, 0.100, 0.106]
    for i in range(30):
        c = pat[i % 4]
        rows.append((c, c + 0.001, c - 0.001, c))
    # 30 баров: восходящий канал
    for i in range(30):
        base = 0.110 + i * 0.0008
        c = base + (0.0006 if i % 2 else 0.0)
        rows.append((c, c + 0.001, c - 0.001, c))

    bars = []
    for i, (o, h, l, c) in enumerate(rows):
        t = i * 300_000
        bars.append(Bar(open_time=t, open=o, high=h, low=l, close=c,
                        volume=1.0 + (i % 5), close_time=t + 299_999))
    return bars


def build_demo():
    Path("runs").mkdir(exist_ok=True)
    bars_5m = _bars()
    # Драйвим VizRecorder напрямую закрытыми 5m (детектор работает по 5m).
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT")
    det = LevelDetector(LevelConfig(swing_n=2, swing_atr_mult=0.0,
                                    min_touches=3, tol_atr_mult=1.5,
                                    require_containment=False))
    from engine.state import MarketState
    t_from = bars_5m[0].open_time
    for b in bars_5m:
        state = MarketState(now=b.close_time, price=b.close, closed_5m=[b],
                            forming_5m=None, new_5m_closed=True, positions=[],
                            equity=1000.0, cash=1000.0, open_orders=[], fills=[])
        f = det.update(state)
        overlays = f.to_overlays(t_from, b.close_time) if f else []
        rec.capture(state, extra=overlays)
    return rec.export(str(Path("runs") / "levels.json"))


if __name__ == "__main__":
    doc = build_demo()
    print(f"runs/levels.json: {len(doc['frames'])} кадров")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_levels_detector.py -k levels_demo -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Manual verification (channels in replay)**

```bash
python -m examples.levels_demo
python viz/serve.py
```
Open the served URL with `?file=../runs/levels.json`. Step with arrows and confirm
two boundary polylines (green support, red resistance) appear once a formation is
detected, and that they update after the range breaks into the ascending channel.

- [ ] **Step 6: Commit**

```bash
git add examples/levels_demo.py tests/test_levels_detector.py
git commit -m "feat(levels): demo exporting detected channels to the visualizer"
```

---

## Final verification

- [ ] Run the full suite: `python -m pytest -q`
  Expected: all tests pass (Спек №1 engine + visualizer + new `test_levels_*`).
- [ ] `python -m examples.levels_demo` creates `runs/levels.json`; manual replay shows channels.

---

## Self-Review (completed by plan author)

**Spec coverage:**
- §3 modules → Tasks 1–7 create each `engine/levels/*` file. ✓
- §4 causal buffer + 5m cadence + lag + no-lookahead → Task 7 (`update` appends `closed_5m[-1]`, gated on `new_5m_closed`) + Task 8 (prefix-invariance test). ✓
- §5 swings (fractal N + ATR) → Task 3. ✓
- §6 RANSAC most-touched + seeds → Task 4. ✓
- §7 formation independent boundaries + classification + `to_overlays` → Task 5. ✓
- §8 composite break + state machine + role flip → Task 6; orchestration of retire/seed → Task 7. ✓
- §9 contract + visualizer integration (`polyline`) → Task 5 (`to_overlays(t_from,t_to)`), Task 9 (replay.js polyline renderer), Task 10 (demo). ✓
- §10 `LevelConfig` hyperparameters → Task 1; `require_containment` wired through to `build_formation` (Tasks 5,7). ✓
- §11 tests per module → Tasks 2–8, 10. ✓
- §13 DoD: deterministic formation/None (Tasks 5,7); range/channel detection (Tasks 5,7); break only on confirmed composite (Task 6); ladder to 30 days + None (Task 7); no-lookahead (Task 8); overlays render in viz (Tasks 9,10); all params in config (Task 1). ✓

**Placeholder scan:** none — every code step is complete. No dead config flags (`require_containment` is now wired).

**Type consistency:** `Swing(time,price,kind,confirmed_at)`, `Line(t0,p0,t1,p1,touches,members)` + `value_at`, `Formation(...)` + `to_overlays(t_from,t_to)`, `LevelConfig` field names, and `best_line(points,tol,seeds)` / `build_formation(..., require_containment=True)` / `BreakState.update(bar,resistance,support,tol,vol_sma)` / `LevelDetector.update(state)` signatures match across all tasks. Overlay dicts use the visualizer's `polyline` schema (`kind/panel/style/points`, points as `[time_ms, price]`) rendered by Task 9.
