"""Исследование трендовой стратегии на честном движке: train/validation сплит,
грид по параметрам, метрики. Цель — прибыльный АЛГОРИТМИЧЕСКИЙ эталон для RL,
адаптивный (пороги в ATR/барах), без подгонки под выборку.

Запуск:
    python -m examples.trend_research              # дефолт-конфиг train+val
    python -m examples.trend_research grid         # грид по параметрам на train
"""
import sys
import time
from pathlib import Path

from engine.loader import load_1m
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.strategy.trend import TrendStrategy, TrendConfig
from engine.strategy.report import summarize

CSV = Path("Data") / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv"
VAL_DAYS = 120                      # последние N дней — out-of-sample валидация
START_CAP = 1000.0

_BARS = None


def bars():
    global _BARS
    if _BARS is None:
        _BARS = load_1m(str(CSV))
    return _BARS


N_FOLDS = 6


def backtest(slice_bars, cfg, scfg):
    """Честный 1m-прогон. Возвращает (eqs, trades, in_pos, n)."""
    sim = Simulator(slice_bars, scfg)
    strat = TrendStrategy(cfg)
    eqs = []
    in_pos = 0
    while not sim.done():
        state = sim.step()
        d = strat.decide(state)
        if d.submit:
            sim.submit(d.submit)
        for cid in d.cancel:
            sim.cancel(cid)
        eqs.append(state.equity)
        if state.positions:
            in_pos += 1
    return eqs, sim.trades, in_pos, len(eqs)


def _metrics(eqs, trades, in_pos, n, bounds, start_cap):
    peak = -1e18; dd = 0.0
    for e in eqs:
        peak = max(peak, e)
        if peak > 0:
            dd = min(dd, e / peak - 1)
    fr = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        prev = eqs[a - 1] if a > 0 else start_cap
        fr.append(eqs[b - 1] / prev - 1)
    s = summarize(trades)
    return {"ret": eqs[-1] / start_cap - 1, "dd": dd, "n": s["n"],
            "win": s["win_rate"], "pf": s["profit_factor"], "fr": fr,
            "expo": in_pos / n}


CONFIGS = [
    ("28d/1d LONG", TrendConfig(entry_n=8064, exit_n=288, allow_short=False)),
    ("28d/1d L/S",  TrendConfig(entry_n=8064, exit_n=288, allow_short=True)),
]
COSTS = [
    ("real",  SimConfig(starting_capital=START_CAP, taker_fee=0.00055, slippage=0.0003)),
    ("consv", SimConfig(starting_capital=START_CAP, taker_fee=0.0022, slippage=0.0005)),
]


def run_full():
    b = bars()
    n = len(b)
    bounds = [int(n * k / N_FOLDS) for k in range(N_FOLDS + 1)]
    bh = [b[bounds[k + 1] - 1].close / b[bounds[k]].close - 1 for k in range(N_FOLDS)]
    hdr = "".join(f"f{k+1:>6}" for k in range(N_FOLDS))
    print(f"честный 1m-движок | {n//1440}д | {N_FOLDS} фолдов по ~{(bounds[1]-bounds[0])//1440}д")
    print(f"{'':18}{hdr}{'ВСЕГО':>9}{'DD':>7}{'n':>5}")
    print(f"{'buy&hold':18}" + "".join(f"{x*100:+6.0f}%" for x in bh)
          + f"{(b[-1].close/b[0].close-1)*100:+8.0f}%")
    for name, cfg in CONFIGS:
        for cname, scfg in COSTS:
            t0 = time.time()
            eqs, trades, ip, nn = backtest(b, cfg, scfg)
            m = _metrics(eqs, trades, ip, nn, bounds, scfg.starting_capital)
            pf = "inf" if m["pf"] == float("inf") else f"{m['pf']:.2f}"
            print(f"{name+' '+cname:18}" + "".join(f"{x*100:+6.0f}%" for x in m["fr"])
                  + f"{m['ret']*100:+8.0f}%{m['dd']*100:+7.0f}%{m['n']:>5}"
                  f"  win{m['win']:.0f}% pf{pf} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    run_full()
