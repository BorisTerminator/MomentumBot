"""Прогон стратегии «Стрэддл уровня» (engine.strategy.level_straddle) на DOGE через движок.

Связка Simulator + LevelDetector + LevelStraddleStrategy + VizRecorder. Печатает сводку
(PnL gross/net, винрейт, PF, DD) с разбивкой по ногам (t1 пробой / t2 фейд) и по причинам
выхода, и пишет runs/straddle.json для реплея в браузере.

Запуск (из корня):
    python -m examples.straddle_run            # 30 дней с начала
    python -m examples.straddle_run 30 60      # 30 дней, отступ 60 дней
Реплей:
    python viz/serve.py  →  http://127.0.0.1:8000/viz/?file=../runs/straddle.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

from engine.loader import load_1m
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.viz_recorder import VizRecorder
from engine.orders import Side
from engine.levels.config import LevelConfig
from engine.levels.detector import LevelDetector
from engine.strategy.level_straddle import LevelStraddleStrategy, StraddleConfig
from engine.strategy.report import summarize, gross_pct, net_pct

CSV = Path("Data") / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv"
SPAN_BARS = 200


def build(days=30, offset_days=0, write_viz=True):
    Path("runs").mkdir(exist_ok=True)
    bars = load_1m(str(CSV))
    start = offset_days * 1440
    sl = bars[start:start + days * 1440]
    print(f"1m-баров в срезе: {len(sl):,} (дней={days}, отступ={offset_days})")

    sim = Simulator(sl, SimConfig())
    det = LevelDetector(LevelConfig(swing_n=3, swing_atr_mult=0.3,
                                    min_touches=3, tol_atr_mult=0.6))
    strat = LevelStraddleStrategy(StraddleConfig())
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT", volume_panel=True) if write_viz else None

    span_ms = SPAN_BARS * 300_000
    while not sim.done():
        state = sim.step()
        view = det.update(state)
        decision = strat.decide(state, view)
        sim.submit(decision.submit)
        for cid in decision.cancel:
            sim.cancel(cid)
        if rec is not None:
            overlays = view.to_overlays(state.now - span_ms, state.now) if view else []
            rec.capture(state, stop=strat.viz_stop, target=strat.viz_target, extra=overlays)

    trades = sim.trades
    _summary(trades)
    if rec is not None:
        doc = rec.export(None)
        doc["trades"] = _trades_layer(trades, doc["frames"])
        out = Path("runs") / "straddle.json"
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"кадров: {len(doc['frames']):,} | сделок: {len(trades):,} | -> {out}")
    return trades


def _summary(trades):
    s = summarize(trades)
    if s["n"] == 0:
        print("сделок нет — стратегия не входила (проверь strength>2 / k_near / пороги уровней)")
        return
    pf = s["profit_factor"]
    print(f"\nВСЕГО: сделок {s['n']} | винрейт {s['win_rate']:.1f}% | PF {pf:.2f}"
          + ("" if pf != float('inf') else " (нет убытков)"))
    print(f"  net {s['net_pct_sum']:+.2f}% | gross {s['gross_pct_sum']:+.2f}% | "
          f"кост {s['cost_pct_sum']:.2f}пп | maxDD {s['max_dd']:.2f}")

    # разбивка по ногам (entry_tag: t1 пробой / t2 фейд)
    for kind, lbl in [("t1", "ПРОБОЙ (сделка1)"), ("t2", "ФЕЙД  (сделка2)")]:
        leg = [t for t in trades if t.entry_tag == kind]
        if not leg:
            continue
        wins = sum(1 for t in leg if (t.pnl - 0) > 0)
        netp = sum(net_pct(t) for t in leg)
        print(f"  {lbl}: {len(leg)} сделок, винрейт {wins/len(leg)*100:.0f}%, net {netp:+.2f}%")
    # причины выхода
    print("  выходы:", dict(Counter(t.exit_tag for t in trades)))


def _trades_layer(trades, frames):
    t_to_i = {f["t"]: f["i"] for f in frames}
    out = []
    for tr in trades:
        ei = t_to_i.get(tr.entry_time)
        if ei is None:
            continue
        out.append({"entry_i": ei, "exit_i": t_to_i.get(tr.exit_time, ei),
                    "side": "long" if tr.side == Side.BUY else "short",
                    "entry_px": tr.entry_price, "exit_px": tr.exit_price,
                    "gross_pct": round(gross_pct(tr), 3), "net_pct": round(net_pct(tr), 3),
                    "entry_tag": tr.entry_tag, "exit_tag": tr.exit_tag})
    return out


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    build(days, offset)
