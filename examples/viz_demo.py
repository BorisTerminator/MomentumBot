"""Демо-прогон для визуализатора: открывает один лонг, ведёт стоп/цель,
пишет ленту кадров в runs/demo.json.

Запуск: python -m examples.viz_demo   (из корня; создаст runs/demo.json)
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
    Path("runs").mkdir(exist_ok=True)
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
    doc = build_demo()
    print(f"runs/demo.json: {len(doc['frames'])} кадров, "
          f"{len(doc['bars_5m'])} закрытых 5m-баров")
