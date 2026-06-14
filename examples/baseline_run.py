"""Прогон baseline-стратегии (Спек №4) на РЕАЛЬНЫХ данных через движок.

Связка Simulator + LevelDetector + FeatureExtractor + BaselineStrategy — санити-чек
всего пайплайна end-to-end. Печатает сводку (PnL в % gross/net, доля костов, винрейт,
профит-фактор, max DD) и пишет runs/baseline_real.json для реплея: вход/выход/стоп/цель
как оверлеи + слой сделок для навигации (клавиши n/p).

Запуск (из корня):
    python -m examples.baseline_run            # 5 дней с начала файла
    python -m examples.baseline_run 7 30       # 7 дней, отступ 30 дней
Затем:
    python viz/serve.py
    открыть  http://127.0.0.1:8000/viz/?file=../runs/baseline_real.json
"""
import json
import sys
from pathlib import Path

from engine.loader import load_1m
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.viz_recorder import VizRecorder
from engine.orders import Side
from engine.levels.config import LevelConfig
from engine.levels.detector import LevelDetector
from engine.features import FeatureExtractor, FeatureConfig
from engine.strategy import BaselineStrategy, StrategyConfig
from engine.strategy.report import summarize, gross_pct, net_pct

CSV = Path("Data") / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv"
SPAN_BARS = 200            # на сколько 5m-баров растягиваем линии канала на экране


def build(days=5, offset_days=0):
    Path("runs").mkdir(exist_ok=True)
    bars = load_1m(str(CSV))
    start = offset_days * 1440
    sl = bars[start:start + days * 1440]
    print(f"1m-баров в срезе: {len(sl):,} (дней={days}, отступ={offset_days})")

    sim = Simulator(sl, SimConfig())
    det = LevelDetector(LevelConfig(swing_n=3, swing_atr_mult=0.3,
                                    min_touches=3, tol_atr_mult=0.6))
    fx = FeatureExtractor(FeatureConfig())
    strat = BaselineStrategy(StrategyConfig())
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT", volume_panel=True)

    span_ms = SPAN_BARS * 300_000
    feats_emitted = 0
    while not sim.done():
        state = sim.step()
        view = det.update(state)
        decision = strat.decide(state, view)          # decide тикает FSM даже на None
        sim.submit(decision.submit)
        for cid in decision.cancel:
            sim.cancel(cid)
        if view is not None:
            if fx.update(state, view) is not None:    # санити: фичевый слой жив
                feats_emitted += 1
            overlays = view.to_overlays(state.now - span_ms, state.now)
            overlays += fx.debug_overlays()           # ⚓ якорь + стена-цель corridor_pos
        else:
            overlays = []
        rec.capture(state, stop=strat.viz_stop, target=strat.viz_target, extra=overlays)

    trades = sim.trades
    _print_summary(trades)
    doc = rec.export(None)
    doc["trades"] = _trades_layer(trades, doc["frames"])
    out = Path("runs") / "baseline_real.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"кадров: {len(doc['frames']):,} | фич выдано: {feats_emitted:,} | "
          f"сделок: {len(trades):,} | -> {out}")
    return doc


def _print_summary(trades):
    s = summarize(trades)
    if s["n"] == 0:
        print("сделок нет — стратегия не входила (проверь пороги/данные)")
        return
    pf = s["profit_factor"]
    print(f"сделок: {s['n']} | винрейт: {s['win_rate']:.1f}% | "
          f"профит-фактор: {pf:.2f}" + ("" if pf != float('inf') else " (нет убытков)"))
    print(f"PnL net: {s['pnl']:+.2f} | по цене (gross): {s['gross_pnl']:+.2f} | "
          f"комиссии: {s['fees']:.2f} | max DD: {s['max_dd']:.2f}")
    print(f"доходность gross: {s['gross_pct_sum']:+.2f}% | net: {s['net_pct_sum']:+.2f}% | "
          f"съедено костами: {s['cost_pct_sum']:.2f} пп")


def _trades_layer(trades, frames):
    """Сделки -> слой для реплея: входы/выходы привязаны к индексам кадров (по времени)."""
    t_to_i = {f["t"]: f["i"] for f in frames}
    out = []
    for tr in trades:
        ei = t_to_i.get(tr.entry_time)
        if ei is None:
            continue
        out.append({
            "entry_i": ei,
            "exit_i": t_to_i.get(tr.exit_time, ei),
            "side": "long" if tr.side == Side.BUY else "short",
            "entry_px": tr.entry_price,
            "exit_px": tr.exit_price,
            "gross_pct": round(gross_pct(tr), 3),
            "net_pct": round(net_pct(tr), 3),
            "entry_tag": tr.entry_tag,
            "exit_tag": tr.exit_tag,
        })
    return out


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    build(days, offset)
