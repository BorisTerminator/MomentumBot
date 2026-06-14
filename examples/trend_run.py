"""Прогон трендовой стратегии (engine/strategy/trend.py) на реальных данных через
честный движок -> runs/trend_real.json для реплея: позиция/PnL в шапке, каналы входа
и выхода как оверлеи, навигация по сделкам (n/p).

Запуск (из корня):
    python -m examples.trend_run            # 120 дней с начала
    python -m examples.trend_run 120 90     # 120 дней, отступ 90 дней
Затем:
    python viz/serve.py
    открыть  http://127.0.0.1:8000/viz/?file=../runs/trend_real.json
"""
import bisect
import json
import sys
from pathlib import Path

from engine.loader import load_1m
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.viz_recorder import VizRecorder, hline
from engine.orders import Side
from engine.strategy.trend import TrendStrategy, TrendConfig
from engine.strategy.report import gross_pct, net_pct
from examples.baseline_run import _print_summary


def _trades_nearest(trades, frames):
    """Сделки -> слой навигации; время fill маппим на БЛИЖАЙШИЙ кадр (кадры на 5m)."""
    times = [f["t"] for f in frames]

    def near(t):
        i = bisect.bisect_left(times, t)
        if i <= 0:
            return frames[0]["i"]
        if i >= len(times):
            return frames[-1]["i"]
        return frames[i if (times[i] - t) < (t - times[i - 1]) else i - 1]["i"]

    return [{
        "entry_i": near(tr.entry_time), "exit_i": near(tr.exit_time),
        "side": "long" if tr.side == Side.BUY else "short",
        "entry_px": tr.entry_price, "exit_px": tr.exit_price,
        "gross_pct": round(gross_pct(tr), 3), "net_pct": round(net_pct(tr), 3),
        "entry_tag": tr.entry_tag, "exit_tag": tr.exit_tag,
    } for tr in trades]

CSV = Path("Data") / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv"
_HI = {"color": "#3fb950", "width": 1.0, "opacity": 0.5}      # верх входного канала
_LO = {"color": "#f85149", "width": 1.0, "opacity": 0.5}      # низ входного канала
_EX = {"color": "#d29922", "width": 1.0, "opacity": 0.4, "dash": "dot"}  # выходной канал


def build(days=120, offset_days=0):
    Path("runs").mkdir(exist_ok=True)
    bars = load_1m(str(CSV))
    start = offset_days * 1440
    sl = bars[start:start + days * 1440]
    print(f"1m-баров: {len(sl):,} (дней={days}, отступ={offset_days})")

    sim = Simulator(sl, SimConfig())
    strat = TrendStrategy(TrendConfig())
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT", volume_panel=True)

    while not sim.done():
        state = sim.step()
        d = strat.decide(state)
        if d.submit:
            sim.submit(d.submit)
        for cid in d.cancel:
            sim.cancel(cid)
        if not state.new_5m_closed:           # кадр на каждое 5m-закрытие (×5 меньше)
            continue
        ov = []
        if strat.don_hi is not None:
            ov = [hline(strat.don_hi, "вход↑", _HI), hline(strat.don_lo, "вход↓", _LO),
                  hline(strat.exit_hi, "", _EX), hline(strat.exit_lo, "", _EX)]
        rec.capture(state, extra=ov)

    trades = sim.trades
    _print_summary(trades)
    doc = rec.export(None)
    doc["trades"] = _trades_nearest(trades, doc["frames"])
    out = Path("runs") / "trend_real.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"кадров: {len(doc['frames']):,} | сделок: {len(trades)} | -> {out}")
    return doc


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    build(days, offset)
