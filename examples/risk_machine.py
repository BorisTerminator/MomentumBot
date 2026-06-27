"""risk_machine — портфельный риск-слой над трендовой корзиной (под-проект №1).

Альфа (Donchian) даёт направление, per-symbol vol-target — размер, портфельный слой
масштабирует суммарную экспозицию (vol-target + circuit-breaker просадки + кап гросса),
держа просадку у ~10%. Причинный pandas-бэктестер, реальные косты.
См. docs/superpowers/specs/2026-06-24-risk-machine-trend-design.md.

Запуск: python -m examples.risk_machine
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

from examples.trend_basket import load, atr_array, FEE, SLIP

BARS_PER_YEAR = 105_120          # 5m баров в году


def donchian_signal(h, l, c, entry_n, exit_n, allow_short):
    """Желаемое направление −1/0/+1 на каждом баре. Каналы по барам < t (shift(1))."""
    n = len(c)
    hi_e = pd.Series(h).shift(1).rolling(entry_n, min_periods=entry_n).max().to_numpy()
    lo_e = pd.Series(l).shift(1).rolling(entry_n, min_periods=entry_n).min().to_numpy()
    hi_x = pd.Series(h).shift(1).rolling(exit_n, min_periods=exit_n).max().to_numpy()
    lo_x = pd.Series(l).shift(1).rolling(exit_n, min_periods=exit_n).min().to_numpy()
    dirn = np.zeros(n)
    pos = 0
    warm = max(entry_n, exit_n) + 1
    for t in range(warm, n):
        if pos == 0:
            if c[t] > hi_e[t]:
                pos = 1
            elif allow_short and c[t] < lo_e[t]:
                pos = -1
        elif pos > 0:
            if c[t] < lo_x[t]:
                pos = -1 if (allow_short and c[t] < lo_e[t]) else 0
        else:
            if c[t] > hi_x[t]:
                pos = 1 if c[t] > hi_e[t] else 0
        dirn[t] = pos
    return dirn


def circuit_breaker(dd, dd_soft=0.06, dd_hard=0.10):
    """dd≥0 — текущая просадка (доля от пика). Мягкий брейкер: 1.0 до soft, 0.0 на hard."""
    if dd <= dd_soft:
        return 1.0
    if dd >= dd_hard:
        return 0.0
    return (dd_hard - dd) / (dd_hard - dd_soft)


def vol_target_scalar(realized_vol, target_vol, clamp=3.0):
    """Скаляр гросса под целевую волу. realized_vol≤0 -> кламп сверху (без деления на ноль)."""
    if realized_vol <= 0:
        return clamp
    return min(clamp, target_vol / realized_vol)


def apply_caps(notional, equity, per_symbol_frac=0.20, gross_frac=1.5):
    """Кап на символ (доля гросса) затем общий гросс (доля equity). Подписанные ноционалы."""
    x = np.asarray(notional, dtype=float).copy()
    gross = np.abs(x).sum()
    if gross > 0:
        cap_sym = per_symbol_frac * gross
        x = np.clip(x, -cap_sym, cap_sym)
    gross = np.abs(x).sum()
    limit = gross_frac * equity
    if gross > limit and gross > 0:
        x *= limit / gross
    return x


def metrics(eq, rets, periods_per_year=BARS_PER_YEAR):
    """Сводка по equity-кривой: доходность, maxDD, Sharpe, CAGR, Calmar."""
    eq = np.asarray(eq, dtype=float)
    rets = np.asarray(rets, dtype=float)
    if len(eq) < 2 or eq[0] <= 0:
        return dict(total=0.0, maxdd=0.0, sharpe=0.0, cagr=0.0, calmar=0.0)
    total = eq[-1] / eq[0] - 1.0
    peak = np.maximum.accumulate(eq)
    maxdd = float(((eq - peak) / np.where(peak > 0, peak, 1.0)).min())
    sd = rets.std()
    sharpe = float(rets.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0
    years = len(eq) / periods_per_year
    cagr = float((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) if years > 0 and eq[-1] > 0 else 0.0
    calmar = float(cagr / abs(maxdd)) if maxdd < -1e-9 else 0.0
    return dict(total=total, maxdd=maxdd, sharpe=sharpe, cagr=cagr, calmar=calmar)


_DEFAULTS = dict(target_vol=0.15, dd_soft=0.06, dd_hard=0.10, per_symbol_frac=0.20,
                 gross_frac=1.5, risk_frac=0.01, atr_period=48, vol_window=288)


def backtest_portfolio(data, entry_n, exit_n, allow_short, risk_on=True, params=None):
    """Причинный портфельный бэктест с риск-слоем. data = list[(h,l,c)] равной длины."""
    p = dict(_DEFAULTS)
    if params:
        p.update(params)
    p["atr_period"] = int(p["atr_period"])               # защита от float в params (срез/range)
    p["vol_window"] = int(p["vol_window"])
    n = len(data[0][2])
    S = len(data)
    sig = [donchian_signal(h, l, c, entry_n, exit_n, allow_short) for (h, l, c) in data]
    atrs = [atr_array(h, l, c, p["atr_period"]) for (h, l, c) in data]
    closes = [c for (_, _, c) in data]

    equity = 1.0
    peak = 1.0
    held = np.zeros(S)
    eq_curve, rets, port_hist = [], [], []
    warm = max(entry_n, exit_n, p["atr_period"]) + 1
    fee_slip = FEE + SLIP
    for t in range(warm, n):
        # 1. P&L удержанием (прошлой позицией) до ресайза
        pnl = sum(held[s] * (closes[s][t] - closes[s][t - 1]) for s in range(S))
        prev_eq = equity
        equity += pnl
        port_hist.append(pnl / prev_eq if prev_eq > 0 else 0.0)
        rets.append(pnl / equity if equity > 0 else 0.0)
        if equity <= 0:
            eq_curve.append(equity)
            continue
        # 2. просадка
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        # 3. множители риск-слоя
        if risk_on:
            if len(port_hist) >= 2:
                rv = float(np.std(port_hist[-p["vol_window"]:])) * np.sqrt(BARS_PER_YEAR)
            else:
                rv = 0.0
            s_vol = vol_target_scalar(rv, p["target_vol"])
            s_dd = circuit_breaker(dd, p["dd_soft"], p["dd_hard"])
        else:
            s_vol = s_dd = 1.0
        # 4. желаемые юниты
        u = np.zeros(S)
        for s in range(S):
            a = atrs[s][t]
            if np.isfinite(a) and a > 0:
                u[s] = sig[s][t] * p["risk_frac"] * equity / a
        # 5. масштаб + капы
        u *= s_vol * s_dd
        notion = np.array([u[s] * closes[s][t] for s in range(S)])
        if risk_on:
            notion = apply_caps(notion, equity, p["per_symbol_frac"], p["gross_frac"])
            u = np.array([notion[s] / closes[s][t] if closes[s][t] > 0 else 0.0
                          for s in range(S)])
        # 6. косты на дельту
        cost = sum(abs(u[s] - held[s]) * closes[s][t] * fee_slip for s in range(S))
        equity -= cost
        held = u
        eq_curve.append(equity)
    return {"equity": np.array(eq_curve), "rets": np.array(rets)}


import json                                              # noqa: E402

DATA = root / "Data"
UNIVERSE = root / "instruments" / "universe.json"


def _align(series_list):
    """Обрезать список (h,l,c) до общей минимальной длины (выравнивание по хвосту)."""
    m = min(len(c) for (_, _, c) in series_list)
    return [(h[-m:], l[-m:], c[-m:]) for (h, l, c) in series_list]


def _row(tag, res):
    m = metrics(res["equity"], res["rets"])
    return (f"{tag:22s} | maxDD {m['maxdd']*100:6.1f}% | total {m['total']*100:+8.1f}% | "
            f"CAGR {m['cagr']*100:+7.1f}% | Calmar {m['calmar']:5.2f} | Sharpe {m['sharpe']:5.2f}")


def main():
    lines = []
    # --- DOGE: длинная история, OOS-хвост 40% ---
    doge = DATA / "DOGEUSDT_bybit_5m_2025-01-01_2026-06-04.csv"
    if doge.exists():
        _, h, l, c = load(str(doge))
        ts = int(len(c) * 0.60)                          # held-out хвост
        d = [(h[ts:], l[ts:], c[ts:])]
        for tag, ron in (("DOGE сырой", False), ("DOGE риск-слой", True)):
            res = backtest_portfolio(d, 2016, 288, allow_short=False, risk_on=ron)
            lines.append(_row(tag, res))
            print(lines[-1])

    # --- корзина альтов (74 дня, слабое доказательство) ---
    with open(UNIVERSE, encoding="utf-8") as f:
        u = json.load(f)
    span = f"{u['train'][0]}_{u['test'][1]}"
    series = []
    for sym in u["universe"]:
        pth = DATA / f"{sym}_bybit_5m_{span}.csv"
        if pth.exists():
            _, h, l, c = load(str(pth))
            series.append((h, l, c))
    if series:
        series = _align(series)
        n = len(series[0][2]); ts = int(n * 0.60)
        d = [(h[ts:], l[ts:], c[ts:]) for (h, l, c) in series]
        for tag, ron in (("корзина сырой", False), ("корзина риск-слой", True)):
            res = backtest_portfolio(d, 576, 144, allow_short=True, risk_on=ron)
            lines.append(_row(tag, res))
            print(lines[-1])

    out = root / "examples" / "probe_out" / "risk_machine_2026-06-24.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nсохранено: {out}")


if __name__ == "__main__":
    main()
