"""Демо: прогон с детектором уровней, формации пишутся в визуализатор.

Запуск: python -m examples.levels_demo   (из корня; создаёт runs/levels.json)
Затем: python viz/serve.py  и открыть ?file=../runs/levels.json
"""
from pathlib import Path

from engine.config import SimConfig
from engine.state import Bar, MarketState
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
    t_from = bars_5m[0].open_time
    for b in bars_5m:
        state = MarketState(now=b.close_time, price=b.close, closed_5m=[b],
                            forming_5m=None, new_5m_closed=True, positions=[],
                            equity=1000.0, cash=1000.0, open_orders=[], fills=[])
        view = det.update(state)
        overlays = view.to_overlays(t_from, b.close_time) if view else []
        rec.capture(state, extra=overlays)
    return rec.export(str(Path("runs") / "levels.json"))


if __name__ == "__main__":
    doc = build_demo()
    print(f"runs/levels.json: {len(doc['frames'])} кадров")
