# Replay Visualizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a browser-based replay visualizer that records a simulation run to JSON and lets you scrub it candle-by-candle with arrow keys, showing candles, limit/stop/target/entry overlays, and a PnL% header.

**Architecture:** Two decoupled parts joined by a JSON contract. Python side: `engine/viz_recorder.py` captures one frame per `Simulator.step()` and exports a single self-contained JSON. Browser side: a static `viz/` app (Plotly.js, no server) loads the JSON, keeps frames in memory, and renders `frames[i]` on each keypress.

**Tech Stack:** Python 3.12 + pytest (recorder, tested), vanilla JS + Plotly.js via CDN (replayer, verified manually). Project root is importable in tests via the existing `conftest.py`.

**Spec:** [docs/superpowers/specs/2026-06-05-replay-visualizer-design.md](../specs/2026-06-05-replay-visualizer-design.md)

---

## File Structure

- Create: `engine/viz_recorder.py` — `VizStyle` (style table), overlay-primitive builders, `VizRecorder` (`capture()` / `export()`). One focused module, mirrors existing `engine/` dataclass style.
- Create: `tests/test_viz_recorder.py` — pytest unit tests for the recorder.
- Create: `examples/viz_demo.py` — `build_demo()` runs a tiny sim with a stub strategy emitting stop/target + volume panel, exports `runs/demo.json`. Importable for testing.
- Create: `viz/index.html` — static shell: Plotly CDN, file input/drag-drop, header bar, chart div, nav legend.
- Create: `viz/style.css` — dark theme styling for shell.
- Create: `viz/replay.js` — load JSON, render frame, keyboard navigation.
- Modify: none in `engine/` core — the recorder only reads `MarketState`.

Recorder internals referenced across tasks (define once, reuse):
- `VizRecorder._frames: list[dict]`, `VizRecorder._bars_5m: list[dict]`, `VizRecorder._markers: list[dict]`.
- Frame dict keys: `i, t, price, n_closed, is_close, forming, header, overlays`.
- Header dict keys: `entry, pnl_pct, position, stop, target`.
- Overlay builders return dicts with `kind` in `{hline, marker, polyline, band, series, label}`.

---

## Task 1: VizStyle + overlay-primitive builders

**Files:**
- Create: `engine/viz_recorder.py`
- Test: `tests/test_viz_recorder.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_viz_recorder.py
from engine.viz_recorder import VizStyle, hline, marker, series


def test_vizstyle_has_default_named_styles():
    s = VizStyle()
    assert s.styles["candle_up"]["color"] == "#3fb950"
    assert s.styles["stop"]["dash"] == "dot"
    assert s.styles["entry"]["width"] == 1.5


def test_vizstyle_override_mutates_named_style():
    s = VizStyle()
    s.override("stop", color="#ff0000", width=3)
    assert s.styles["stop"]["color"] == "#ff0000"
    assert s.styles["stop"]["width"] == 3


def test_hline_builder_shape():
    o = hline(0.1605, "СТОП", "stop")
    assert o == {"kind": "hline", "panel": "price", "y": 0.1605,
                 "label": "СТОП", "style": "stop"}


def test_marker_builder_shape():
    o = marker(7, 0.1631, "triangle-up", "entry")
    assert o["kind"] == "marker" and o["x"] == 7 and o["shape"] == "triangle-up"


def test_series_builder_targets_panel():
    o = series("volume", [1.0, 2.0, 3.0])
    assert o["kind"] == "series" and o["panel"] == "volume"
    assert o["values"] == [1.0, 2.0, 3.0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_viz_recorder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'engine.viz_recorder'`

- [ ] **Step 3: Write minimal implementation**

```python
# engine/viz_recorder.py
from dataclasses import dataclass, field


_DEFAULT_STYLES = {
    "candle_up":   {"color": "#3fb950"},
    "candle_down": {"color": "#f85149"},
    "forming":     {"color": "#8b949e", "dash": "dot"},
    "stop":        {"color": "#d29922", "width": 2,   "dash": "dot"},
    "target":      {"color": "#2dd4bf", "width": 1.5, "dash": "dash"},
    "entry":       {"color": "#58a6ff", "width": 1.5, "dash": "dash"},
    "buy_limit":   {"color": "#3fb950", "width": 1.5, "dash": "dash"},
    "sell_limit":  {"color": "#f85149", "width": 1.5, "dash": "dash"},
}


@dataclass
class VizStyle:
    """Именованная таблица стилей → сериализуется в meta.styles."""
    styles: dict = field(
        default_factory=lambda: {k: dict(v) for k, v in _DEFAULT_STYLES.items()})

    def override(self, name: str, **kw) -> "VizStyle":
        self.styles.setdefault(name, {}).update(kw)
        return self


# --- примитивы рисования (API оверлеев) ---

def hline(y, label, style, panel="price"):
    return {"kind": "hline", "panel": panel, "y": y, "label": label, "style": style}


def marker(x, y, shape, style, panel="price"):
    return {"kind": "marker", "panel": panel, "x": x, "y": y,
            "shape": shape, "style": style}


def polyline(points, style, panel="price"):
    return {"kind": "polyline", "panel": panel, "points": points, "style": style}


def band(y0, y1, label, style, panel="price"):
    return {"kind": "band", "panel": panel, "y0": y0, "y1": y1,
            "label": label, "style": style}


def series(panel, values, style="series"):
    return {"kind": "series", "panel": panel, "values": values, "style": style}


def label(x, y, text, style, panel="price"):
    return {"kind": "label", "panel": panel, "x": x, "y": y,
            "text": text, "style": style}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_viz_recorder.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/viz_recorder.py tests/test_viz_recorder.py
git commit -m "feat: VizStyle and overlay-primitive builders"
```

---

## Task 2: VizRecorder.capture — frame core + header

**Files:**
- Modify: `engine/viz_recorder.py`
- Test: `tests/test_viz_recorder.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_viz_recorder.py  (append)
from engine.state import MarketState, Bar
from engine.orders import Position, Side
from engine.config import SimConfig
from engine.viz_recorder import VizRecorder


def _state(price, **kw):
    base = dict(now=0, price=price, closed_5m=[], forming_5m=None,
                new_5m_closed=False, positions=[], equity=1000.0,
                cash=1000.0, open_orders=[], fills=[])
    base.update(kw)
    return MarketState(**base)


def test_frame_core_fields():
    rec = VizRecorder(SimConfig(), window=120)
    forming = Bar(open_time=0, open=0.1, high=0.11, low=0.09,
                  close=0.105, volume=3.0, close_time=59_999)
    rec.capture(_state(0.105, now=59_999, forming_5m=forming))
    f = rec._frames[0]
    assert f["i"] == 0 and f["t"] == 59_999 and f["price"] == 0.105
    assert f["n_closed"] == 0 and f["is_close"] is False
    assert f["forming"]["c"] == 0.105 and f["forming"]["v"] == 3.0


def test_header_flat_when_no_position():
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.10))
    h = rec._frames[0]["header"]
    assert h["position"] == "—"
    assert h["entry"] is None and h["pnl_pct"] is None


def test_header_long_pnl_pct():
    pos = Position(id=1, side=Side.BUY, qty=250.0,
                   entry_price=0.16310, entry_time=0)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.16692, positions=[pos]))   # +2.342%
    h = rec._frames[0]["header"]
    assert h["entry"] == 0.16310
    assert abs(h["pnl_pct"] - 2.342) < 0.01
    assert h["position"] == "LONG 250"


def test_header_short_pnl_sign_positive_when_price_falls():
    pos = Position(id=1, side=Side.SELL, qty=100.0,
                   entry_price=0.100, entry_time=0)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.099, positions=[pos]))     # short, price down -> +1%
    assert rec._frames[0]["header"]["pnl_pct"] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_viz_recorder.py -k "frame_core or header" -v`
Expected: FAIL with `AttributeError`/`TypeError` (VizRecorder not defined yet)

- [ ] **Step 3: Write minimal implementation**

Append to `engine/viz_recorder.py`:

```python
import json
from datetime import datetime, timezone
from pathlib import Path

from engine.orders import Side


def _ohlcv(bar):
    if bar is None:
        return None
    return {"o": bar.open, "h": bar.high, "l": bar.low,
            "c": bar.close, "v": bar.volume}


def _bar_with_time(bar):
    d = _ohlcv(bar)
    d["t"] = bar.open_time
    return d


class VizRecorder:
    def __init__(self, config, style=None, symbol="DOGEUSDT",
                 window=120, volume_panel=False):
        self.config = config
        self.style = style or VizStyle()
        self.symbol = symbol
        self.window = window
        self.volume_panel = volume_panel
        self._bars_5m: list[dict] = []
        self._frames: list[dict] = []
        self._markers: list[dict] = []

    def _header(self, pos, price, stop, target):
        if pos is None:
            return {"entry": None, "pnl_pct": None, "position": "—",
                    "stop": stop, "target": target}
        sign = 1.0 if pos.side == Side.BUY else -1.0
        pnl_pct = sign * (price - pos.entry_price) / pos.entry_price * 100.0
        return {"entry": pos.entry_price, "pnl_pct": round(pnl_pct, 4),
                "position": f"{pos.side.name} {pos.qty:g}",
                "stop": stop, "target": target}

    def capture(self, state, stop=None, target=None, extra=None):
        if state.new_5m_closed and state.closed_5m:
            self._bars_5m.append(_bar_with_time(state.closed_5m[-1]))
        pos = state.positions[0] if state.positions else None
        self._frames.append({
            "i": len(self._frames),
            "t": state.now,
            "price": state.price,
            "n_closed": len(self._bars_5m),
            "is_close": bool(state.new_5m_closed),
            "forming": _ohlcv(state.forming_5m),
            "header": self._header(pos, state.price, stop, target),
            "overlays": [],
        })
```

Note: `Side.name` gives `BUY`/`SELL` → `"LONG 250"` requires mapping. Use:

```python
                "position": f"{'LONG' if pos.side == Side.BUY else 'SHORT'} {pos.qty:g}",
```

Replace the `position` line in `_header` with the mapped version above.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_viz_recorder.py -k "frame_core or header" -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add engine/viz_recorder.py tests/test_viz_recorder.py
git commit -m "feat: VizRecorder.capture frame core and PnL% header"
```

---

## Task 3: capture — auto overlays (entry/stop/target/limits/fills)

**Files:**
- Modify: `engine/viz_recorder.py` (extend `capture`)
- Test: `tests/test_viz_recorder.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_viz_recorder.py  (append)
from engine.orders import Order, Fill


def test_overlays_entry_stop_target_and_limits():
    pos = Position(id=1, side=Side.BUY, qty=250.0,
                   entry_price=0.1631, entry_time=0)
    order = Order(id=2, side=Side.SELL, price=0.1685, qty=250.0)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.165, positions=[pos], open_orders=[order]),
                stop=0.1605, target=0.1672)
    ov = rec._frames[0]["overlays"]
    pairs = {(o["kind"], o.get("label")) for o in ov}
    assert ("hline", "ВХОД") in pairs
    assert ("hline", "СТОП") in pairs
    assert ("hline", "ЦЕЛЬ") in pairs
    assert ("hline", "SELL LIMIT") in pairs
    h = rec._frames[0]["header"]
    assert h["stop"] == 0.1605 and h["target"] == 0.1672


def test_fill_creates_persistent_marker():
    fill = Fill(order_id=1, side=Side.BUY, price=0.099, qty=100.0,
                fee=0.02, time=59_999)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.099, fills=[fill]))
    rec.capture(_state(0.100))   # marker persists into later frames
    m0 = [o for o in rec._frames[0]["overlays"] if o["kind"] == "marker"]
    m1 = [o for o in rec._frames[1]["overlays"] if o["kind"] == "marker"]
    assert len(m0) == 1 and m0[0]["shape"] == "triangle-up"
    assert len(m1) == 1   # still shown one frame later


def test_extra_overlays_passthrough():
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.10), extra=[band(0.10, 0.11, "RANGE", "entry")])
    assert any(o["kind"] == "band" for o in rec._frames[0]["overlays"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_viz_recorder.py -k "overlays or fill_creates or extra_overlays" -v`
Expected: FAIL (overlays list is empty)

- [ ] **Step 3: Write minimal implementation**

In `capture`, replace the `"overlays": []` line and assemble overlays before building the frame dict. Insert this block right after computing `pos` and before `self._frames.append(...)`:

```python
        ov = []
        if pos is not None:
            ov.append(hline(pos.entry_price, "ВХОД", "entry"))
        if stop is not None:
            ov.append(hline(stop, "СТОП", "stop"))
        if target is not None:
            ov.append(hline(target, "ЦЕЛЬ", "target"))
        for o in state.open_orders:
            st = "buy_limit" if o.side == Side.BUY else "sell_limit"
            txt = "BUY LIMIT" if o.side == Side.BUY else "SELL LIMIT"
            ov.append(hline(o.price, txt, st))
        for fll in state.fills:
            shape = "triangle-up" if fll.side == Side.BUY else "triangle-down"
            self._markers.append(marker(len(self._bars_5m), fll.price, shape, "entry"))
        ov.extend(self._markers)
        if extra:
            ov.extend(extra)
```

Then set `"overlays": ov,` in the appended frame dict.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_viz_recorder.py -v`
Expected: PASS (all tests so far green)

- [ ] **Step 5: Commit**

```bash
git add engine/viz_recorder.py tests/test_viz_recorder.py
git commit -m "feat: capture auto-overlays for entry/stop/target/limits/fills"
```

---

## Task 4: export() — meta, volume panel, determinism

**Files:**
- Modify: `engine/viz_recorder.py` (add `export`, `_meta`)
- Test: `tests/test_viz_recorder.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_viz_recorder.py  (append)
import json


def test_export_writes_valid_doc(tmp_path):
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT", volume_panel=True)
    closed = Bar(open_time=0, open=0.1, high=0.11, low=0.09,
                 close=0.1, volume=5.0, close_time=59_999)
    rec.capture(_state(0.1, closed_5m=[closed], new_5m_closed=True))
    p = tmp_path / "run.json"
    rec.export(str(p))
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["meta"]["symbol"] == "DOGEUSDT"
    assert doc["meta"]["window"] == 120
    assert any(panel["id"] == "volume" for panel in doc["meta"]["panels"])
    assert "candle_up" in doc["meta"]["styles"]
    assert len(doc["frames"]) == 1 and len(doc["bars_5m"]) == 1
    assert doc["bars_5m"][0]["v"] == 5.0


def test_export_without_volume_panel_has_only_price():
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.1))
    doc = rec.export(None)
    assert [p["id"] for p in doc["meta"]["panels"]] == ["price"]


def test_frames_deterministic_across_runs():
    def run():
        rec = VizRecorder(SimConfig())
        for i in range(3):
            rec.capture(_state(0.10 + i * 0.001, now=i))
        return rec
    a, b = run(), run()
    assert a._frames == b._frames
    assert a._bars_5m == b._bars_5m
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_viz_recorder.py -k "export or deterministic" -v`
Expected: FAIL with `AttributeError: 'VizRecorder' object has no attribute 'export'`

- [ ] **Step 3: Write minimal implementation**

Append methods to `VizRecorder`:

```python
    def _meta(self):
        panels = [{"id": "price", "role": "price", "height": 0.75}]
        if self.volume_panel:
            panels[0]["height"] = 0.75
            panels.append({"id": "volume", "role": "series", "height": 0.25})
        return {
            "symbol": self.symbol,
            "price_tick": self.config.price_tick,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "window": self.window,
            "panels": panels,
            "styles": self.style.styles,
        }

    def export(self, path):
        doc = {"meta": self._meta(), "bars_5m": self._bars_5m,
               "frames": self._frames}
        if path is not None:
            Path(path).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return doc
```

Determinism note: `generated_at` is wall-clock and therefore not compared; the determinism test asserts only `_frames` and `_bars_5m`, which are pure functions of the captured states.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_viz_recorder.py -v`
Expected: PASS (all recorder tests green)

- [ ] **Step 5: Commit**

```bash
git add engine/viz_recorder.py tests/test_viz_recorder.py
git commit -m "feat: VizRecorder.export with meta, volume panel, determinism"
```

---

## Task 5: examples/viz_demo.py — end-to-end run → JSON

**Files:**
- Create: `examples/viz_demo.py`
- Test: `tests/test_viz_recorder.py` (one integration test)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_viz_recorder.py  (append)
def test_build_demo_produces_frames_with_levels():
    from examples.viz_demo import build_demo
    doc = build_demo()
    assert len(doc["frames"]) > 0
    assert len(doc["bars_5m"]) >= 1
    labels = {o.get("label")
              for f in doc["frames"] for o in f["overlays"]}
    assert "СТОП" in labels and "ЦЕЛЬ" in labels and "ВХОД" in labels
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_viz_recorder.py -k build_demo -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'examples.viz_demo'`

- [ ] **Step 3: Write minimal implementation**

```python
# examples/viz_demo.py
"""Демо-прогон для визуализатора: открывает один лонг, ведёт стоп/цель,
пишет ленту кадров в runs/demo.json.

Запуск: python examples/viz_demo.py   (создаст runs/demo.json)
Затем открыть viz/index.html и загрузить этот JSON.
"""
from pathlib import Path

from engine.config import SimConfig
from engine.simulator import Simulator
from engine.state import Bar
from engine.orders import Order, Side
from engine.viz_recorder import VizRecorder


def _bars():
    """30 минуток: цена проседает к 0.099 (вход long), затем растёт к 0.103."""
    path = [0.100, 0.100, 0.0995, 0.099, 0.0992, 0.100, 0.1005, 0.101,
            0.1008, 0.1012, 0.1015, 0.1018, 0.102, 0.1022, 0.1025,
            0.1028, 0.103, 0.1028, 0.1025, 0.1027, 0.103, 0.1032,
            0.1031, 0.1033, 0.1035, 0.1034, 0.1036, 0.1038, 0.1037, 0.104]
    bars = []
    prev = path[0]
    for i, c in enumerate(path):
        t = i * 60_000
        hi = max(prev, c) + 0.0003
        lo = min(prev, c) - 0.0003
        bars.append(Bar(open_time=t, open=prev, high=hi, low=lo,
                        close=c, volume=1.0 + i, close_time=t + 59_999))
        prev = c
    return bars


def build_demo():
    sim = Simulator(_bars(), SimConfig())
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT", volume_panel=True)
    submitted = False
    while not sim.done():
        s = sim.step()
        stop = target = None
        if s.positions:
            entry = s.positions[0].entry_price
            stop = round(entry * 0.99, 5)
            target = round(entry * 1.03, 5)
        rec.capture(s, stop=stop, target=target)
        if not submitted and s.now == 59_999:
            sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
            submitted = True
    return rec.export(str(Path("runs") / "demo.json"))


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    doc = build_demo()
    print(f"runs/demo.json: {len(doc['frames'])} кадров, "
          f"{len(doc['bars_5m'])} закрытых 5m-баров")
```

Note: `build_demo()` writes to `runs/demo.json` relative to CWD. The test runs from project root (pytest rootdir), so create `runs/` if missing — add `Path('runs').mkdir(exist_ok=True)` at the top of `build_demo` so the test does not depend on `__main__`.

Add this line as the first statement inside `build_demo()`:

```python
    Path("runs").mkdir(exist_ok=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_viz_recorder.py -k build_demo -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add examples/viz_demo.py tests/test_viz_recorder.py
git commit -m "feat: viz_demo end-to-end run exporting runs/demo.json"
```

---

## Task 6: viz/ static shell (index.html + style.css)

**Files:**
- Create: `viz/index.html`
- Create: `viz/style.css`

This task has no automated test (no JS test framework in the project, per spec §8). Verification is the manual checklist in Step 3.

- [ ] **Step 1: Create `viz/index.html`**

```html
<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Replay Visualizer · MomentumBot</title>
  <link rel="stylesheet" href="style.css">
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js" charset="utf-8"></script>
</head>
<body>
  <div id="header">
    <span id="meta-label">Загрузите JSON прогона →</span>
    <input type="file" id="file" accept="application/json">
    <span class="spacer"></span>
    <span class="hfield">Цена входа <b id="h-entry">—</b></span>
    <span class="hfield">PnL <b id="h-pnl">—</b></span>
    <span class="hfield">Позиция <b id="h-pos">—</b></span>
    <span class="hfield">Стоп <b id="h-stop">—</b></span>
    <span class="hfield">Цель <b id="h-target">—</b></span>
  </div>

  <div id="chart"></div>

  <div id="nav">
    <span>← / → &nbsp;1 минута</span>
    <span>↑ / ↓ &nbsp;±10 закрытых 5m</span>
    <span>Home / End &nbsp;в начало / конец</span>
    <span class="spacer"></span>
    <span id="frame-label">кадр — / —</span>
  </div>

  <script src="replay.js"></script>
</body>
</html>
```

- [ ] **Step 2: Create `viz/style.css`**

```css
* { box-sizing: border-box; }
body {
  margin: 0; background: #0e1116; color: #c9d1d9;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px;
}
#header, #nav {
  display: flex; gap: 22px; align-items: center;
  padding: 10px 16px; background: #161b22; border-bottom: 1px solid #2a2f37;
}
#nav { border-bottom: none; border-top: 1px solid #2a2f37; color: #8b949e; }
.spacer { margin-left: auto; }
.hfield { color: #8b949e; }
.hfield b { color: #e6edf3; }
#h-pnl.pos { color: #3fb950; }
#h-pnl.neg { color: #f85149; }
#chart { width: 100vw; height: calc(100vh - 96px); }
#file { color: #c9d1d9; }
```

- [ ] **Step 3: Manual verification**

Open `viz/index.html` in a browser (double-click or `file://`).
Expected:
- Dark page with a top header bar containing a file picker and the five header fields (all showing `—`).
- An empty chart area filling the middle.
- A bottom nav legend with the key hints.
- No console errors except that `replay.js` does nothing yet (it doesn't exist until Task 7 — to verify Task 6 alone, temporarily ignore the 404 for `replay.js`).

- [ ] **Step 4: Commit**

```bash
git add viz/index.html viz/style.css
git commit -m "feat: viz static shell (header, chart area, nav legend)"
```

---

## Task 7: viz/replay.js — render + keyboard navigation

**Files:**
- Create: `viz/replay.js`

No automated test (manual checklist in Step 2). Keep navigation math in the small pure function `jumpToClose()` so its correctness is self-evident.

- [ ] **Step 1: Create `viz/replay.js`**

```javascript
// Replay visualizer: loads a run JSON, renders frames[i] with Plotly,
// navigates with arrow keys. All frames live in memory.
'use strict';

let DOC = null;        // full document {meta, bars_5m, frames}
let IDX = 0;           // current frame index
let CLOSE_IDX = [];    // frame indices where is_close === true (for ↑/↓ jumps)

const $ = (id) => document.getElementById(id);

function dashOf(style) {           // Plotly dash names
  return style && style.dash ? style.dash : 'solid';
}
function styleOf(name) {
  const s = (DOC.meta.styles || {})[name] || {};
  return { color: s.color || '#8b949e', width: s.width || 1.5, dash: dashOf(s) };
}

// Pure: from a frame index, jump n closed-bars forward (n>0) or back (n<0).
function jumpToClose(idx, n) {
  if (CLOSE_IDX.length === 0) return clamp(idx + n * 5, 0, DOC.frames.length - 1);
  // position of the last close at or before idx
  let pos = 0;
  while (pos < CLOSE_IDX.length && CLOSE_IDX[pos] <= idx) pos++;
  pos = clamp(pos - 1 + n, 0, CLOSE_IDX.length - 1);
  return CLOSE_IDX[pos];
}
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function loadDoc(doc) {
  DOC = doc;
  IDX = 0;
  CLOSE_IDX = doc.frames.filter(f => f.is_close).map(f => f.i);
  $('meta-label').textContent =
    `${doc.meta.symbol} · ${doc.frames.length} кадров`;
  render();
}

function visibleBars(frame) {
  const window = DOC.meta.window || 120;
  const start = Math.max(0, frame.n_closed - window);
  const closed = DOC.bars_5m.slice(start, frame.n_closed);
  return { start, closed };
}

function render() {
  const f = DOC.frames[IDX];
  const { start, closed } = visibleBars(f);

  const up = styleOf('candle_up').color;
  const down = styleOf('candle_down').color;

  // closed candles: numeric x = absolute bar index
  const xs = closed.map((_, k) => start + k);
  const closedTrace = {
    type: 'candlestick', x: xs,
    open: closed.map(b => b.o), high: closed.map(b => b.h),
    low: closed.map(b => b.l), close: closed.map(b => b.c),
    increasing: { line: { color: up } }, decreasing: { line: { color: down } },
    name: '5m', xaxis: 'x', yaxis: 'y', showlegend: false,
  };
  const traces = [closedTrace];

  // forming bar (dashed outline style)
  if (f.forming) {
    const fc = styleOf('forming').color;
    traces.push({
      type: 'candlestick', x: [f.n_closed],
      open: [f.forming.o], high: [f.forming.h],
      low: [f.forming.l], close: [f.forming.c],
      increasing: { line: { color: fc } }, decreasing: { line: { color: fc } },
      name: 'forming', xaxis: 'x', yaxis: 'y', showlegend: false,
    });
  }

  // volume sub-panel (role: series) sourced from bars_5m[].v
  const hasVol = (DOC.meta.panels || []).some(p => p.id === 'volume');
  if (hasVol) {
    traces.push({
      type: 'bar', x: xs, y: closed.map(b => b.v),
      marker: { color: '#30363d' }, xaxis: 'x', yaxis: 'y2', showlegend: false,
    });
  }

  // overlays
  const shapes = [];
  const annotations = [];
  const markerX = [], markerY = [], markerSym = [], markerColor = [];
  for (const o of f.overlays) {
    if (o.kind === 'hline') {
      const st = styleOf(o.style);
      shapes.push({
        type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: o.y, y1: o.y,
        line: { color: st.color, width: st.width, dash: st.dash },
      });
      annotations.push({
        xref: 'paper', x: 1, yref: 'y', y: o.y, xanchor: 'right',
        text: o.label || '', showarrow: false,
        font: { color: st.color, size: 11 }, bgcolor: '#0e1116',
      });
    } else if (o.kind === 'band') {
      const st = styleOf(o.style);
      shapes.push({
        type: 'rect', xref: 'paper', x0: 0, x1: 1, yref: 'y',
        y0: o.y0, y1: o.y1, line: { width: 0 },
        fillcolor: st.color, opacity: 0.12,
      });
    } else if (o.kind === 'marker') {
      const st = styleOf(o.style);
      markerX.push(o.x); markerY.push(o.y);
      markerSym.push(o.shape || 'circle'); markerColor.push(st.color);
    }
  }
  if (markerX.length) {
    traces.push({
      type: 'scatter', mode: 'markers', x: markerX, y: markerY,
      marker: { symbol: markerSym, color: markerColor, size: 11 },
      xaxis: 'x', yaxis: 'y', showlegend: false,
    });
  }

  const layout = {
    paper_bgcolor: '#0e1116', plot_bgcolor: '#0e1116',
    font: { color: '#8b949e' }, margin: { l: 60, r: 90, t: 8, b: 24 },
    xaxis: {
      range: [f.n_closed - (DOC.meta.window || 120), f.n_closed + 1],
      gridcolor: '#1c2128', rangeslider: { visible: false },
    },
    yaxis: { domain: hasVol ? [0.26, 1] : [0, 1], gridcolor: '#1c2128' },
    shapes, annotations, dragmode: false,
  };
  if (hasVol) layout.yaxis2 = { domain: [0, 0.2], gridcolor: '#1c2128' };

  Plotly.react('chart', traces, layout, { displayModeBar: false });
  renderHeader(f.header);
  $('frame-label').textContent = `кадр ${IDX + 1} / ${DOC.frames.length}`;
}

function fmt(v) { return (v === null || v === undefined) ? '—' : v; }

function renderHeader(h) {
  $('h-entry').textContent = fmt(h.entry);
  $('h-pos').textContent = h.position;
  $('h-stop').textContent = fmt(h.stop);
  $('h-target').textContent = fmt(h.target);
  const pnl = $('h-pnl');
  if (h.pnl_pct === null || h.pnl_pct === undefined) {
    pnl.textContent = '—'; pnl.className = '';
  } else {
    pnl.textContent = (h.pnl_pct >= 0 ? '+' : '') + h.pnl_pct.toFixed(2) + '%';
    pnl.className = h.pnl_pct >= 0 ? 'pos' : 'neg';
  }
}

document.addEventListener('keydown', (e) => {
  if (!DOC) return;
  const last = DOC.frames.length - 1;
  if (e.key === 'ArrowRight') IDX = clamp(IDX + 1, 0, last);
  else if (e.key === 'ArrowLeft') IDX = clamp(IDX - 1, 0, last);
  else if (e.key === 'ArrowUp') IDX = jumpToClose(IDX, 10);
  else if (e.key === 'ArrowDown') IDX = jumpToClose(IDX, -10);
  else if (e.key === 'Home') IDX = 0;
  else if (e.key === 'End') IDX = last;
  else return;
  e.preventDefault();
  render();
});

$('file').addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => loadDoc(JSON.parse(reader.result));
  reader.readAsText(file);
});

// Optional ?file=path auto-load (works when served over http)
const qp = new URLSearchParams(location.search).get('file');
if (qp) {
  fetch(qp).then(r => r.json()).then(loadDoc).catch(() => {});
}
```

- [ ] **Step 2: Manual verification**

Generate the demo and open the app:

```bash
python examples/viz_demo.py
# then serve so fetch/?file works, or just use the file picker:
python -m http.server 8000 --directory viz
```

Open `http://localhost:8000/?file=../runs/demo.json` (or open `viz/index.html`
and pick `runs/demo.json` with the file input).

Verify the DoD:
- Candles render; the rightmost bar is the dashed/grey forming bar.
- `→` / `←` advance/retreat one minute; the forming bar grows/shrinks and new
  closed bars appear at 5-bar boundaries.
- `↑` / `↓` jump ±10 closed 5m bars.
- `Home` / `End` jump to first/last frame.
- After the long fills, the header shows Цена входа, PnL % (green when price is
  above entry), Позиция `LONG 100`, Стоп and Цель; blue entry line + yellow stop
  + teal target lines appear on the chart; an entry triangle marker is shown.
- A volume sub-panel is visible at the bottom (proof of the extensible panel).
- Editing a color/width in `meta.styles` (e.g. via `VizStyle().override('stop', color='#ff00ff', width=4)` in a quick run) changes the stop line appearance.

- [ ] **Step 3: Commit**

```bash
git add viz/replay.js
git commit -m "feat: replay.js render and keyboard navigation"
```

---

## Final verification

- [ ] Run the full suite: `python -m pytest -q`
  Expected: all tests pass (existing engine tests + new `test_viz_recorder.py`).
- [ ] Run `python examples/viz_demo.py`; confirm `runs/demo.json` is created and the manual checklist in Task 7 Step 2 passes.
- [ ] Confirm `runs/` is ignored or intentionally committed (add `runs/` to `.gitignore` if these artifacts should not be tracked).

---

## Self-Review (completed by plan author)

**Spec coverage:**
- Candles + forming bar → Task 7 render; recorder forming in Task 2. ✓
- Limit orders → Task 3 (auto hlines from `open_orders`). ✓
- Dynamic stop + target → Task 3 (`stop`/`target` args → hlines + header), demo trails them in Task 5. ✓
- PnL% header → Task 2 (`_header`, pnl from entry), Task 7 renders/colors it. ✓
- Configurable colors/width → Task 1 `VizStyle`, Task 4 serialized to `meta.styles`, Task 7 `styleOf`. ✓
- Arrow navigation (←/→ 1m, ↑/↓ ±10 closed 5m) → Task 7 keydown + `jumpToClose`. ✓
- Replay model + static export + JSON contract → Tasks 2–4. ✓
- Extensible overlay API (hline/marker/polyline/band/series/label) + sub-panels → Task 1 builders, Task 7 renderers + volume panel. ✓
- Entry line exactly at entry price + triangle marker → Task 3 (entry hline at `pos.entry_price`) + fill marker. ✓
- Determinism + tests → Task 4. ✓

**Placeholder scan:** none — every code step contains full content.

**Type consistency:** frame keys (`i,t,price,n_closed,is_close,forming,header,overlays`), header keys (`entry,pnl_pct,position,stop,target`), and overlay `kind`/`style` names match across recorder (Tasks 1–4) and `replay.js` (Task 7).
