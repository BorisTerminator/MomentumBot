"""Прогон детектора уровней на РЕАЛЬНЫХ данных через движок.

Идёт по 1m-барам настоящего DOGEUSDT через Simulator, на каждом закрытии 5m
строит формацию (канал/диапазон) и пишет её границы в визуализатор. Потом
можно листать стрелками и смотреть, как строятся линии и где ломаются.

Запуск (из корня):
    python -m examples.levels_run            # 5 дней с начала файла
    python -m examples.levels_run 7 30        # 7 дней, отступ 30 дней от начала

Затем:
    python viz/serve.py
    открыть  http://127.0.0.1:8000/viz/?file=../runs/levels_real.json
"""
import sys
from pathlib import Path

from engine.loader import load_1m
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.viz_recorder import VizRecorder
from engine.levels.config import LevelConfig
from engine.levels.detector import LevelDetector

CSV = Path("Data") / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv"
SPAN_BARS = 200            # на сколько 5m-баров растягиваем линии канала на экране


def build(days=5, offset_days=0):
    Path("runs").mkdir(exist_ok=True)
    bars = load_1m(str(CSV))
    start = offset_days * 1440
    sl = bars[start:start + days * 1440]
    print(f"1m-баров в срезе: {len(sl):,} "
          f"(дней={days}, отступ={offset_days})")

    sim = Simulator(sl, SimConfig())
    # чуть мягче дефолтов, чтобы формации появлялись чаще на обзор
    det = LevelDetector(LevelConfig(swing_n=3, swing_atr_mult=0.3,
                                    min_touches=3, tol_atr_mult=0.6))
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT", volume_panel=True)

    span_ms = SPAN_BARS * 300_000
    with_channel = 0
    while not sim.done():
        state = sim.step()
        view = det.update(state)
        if view:
            if view.channel:
                with_channel += 1
            overlays = view.to_overlays(state.now - span_ms, state.now)
        else:
            overlays = []
        rec.capture(state, extra=overlays)

    doc = rec.export(str(Path("runs") / "levels_real.json"))
    frames_with_lines = sum(
        1 for fr in doc["frames"]
        if any(o["kind"] == "polyline" for o in fr["overlays"]))
    frames_with_levels = sum(
        1 for fr in doc["frames"]
        if any(o["kind"] == "hline" for o in fr["overlays"]))
    print(f"кадров: {len(doc['frames']):,} | с активным каналом: {with_channel:,} "
          f"| кадров с каналом: {frames_with_lines:,} "
          f"| кадров с уровнями: {frames_with_levels:,}")
    return doc


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    build(days, offset)
