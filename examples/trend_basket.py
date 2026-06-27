"""Чистая торговля без стакана: трендовый (Donchian) бот с vol-targeting на КОРЗИНЕ.

Дополняет examples/trend_research.py (тот — честный движок на DOGE 1m). Здесь —
лёгкий причинный бэктестер на 5m, чтобы прогнать тренд на корзине из 30 волатильных
альтов + DOGE и понять: трендовый эдж — это класс или фишка DOGE? Held-out OOS,
реальные косты, vol-targeting. Без lookahead (каналы/ATR по барам строго до t).

Запуск: python examples/trend_basket.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "Data")
UNIVERSE_JSON = os.path.join(HERE, "..", "instruments", "universe.json")
BARS_PER_YEAR = 105_120          # 5m баров в году
FEE = 0.00055                    # Bybit taker
SLIP = 0.0005


def to_ms(d):
    return int(pd.Timestamp(d, tz="UTC").timestamp() * 1000)


def load(path):
    df = pd.read_csv(path)
    return (df["Open time"].to_numpy(np.int64), df["High"].to_numpy(float),
            df["Low"].to_numpy(float), df["Close"].to_numpy(float))


def atr_array(h, l, c, period=48):
    n = len(c)
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    pc = c[:-1]
    tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - pc), np.abs(l[1:] - pc)])
    return pd.Series(tr).rolling(period, min_periods=period).mean().to_numpy()


def backtest(h, l, c, entry_n, exit_n, allow_short, risk_frac=0.01,
             start_idx=0, fee=FEE, slip=SLIP, atr_period=48):
    """(equity_curve, bar_returns, n_trades) на [start_idx:]. Каналы/ATR — по барам <t."""
    n = len(c)
    atr = atr_array(h, l, c, atr_period)
    hi_e = pd.Series(h).shift(1).rolling(entry_n, min_periods=entry_n).max().to_numpy()
    lo_e = pd.Series(l).shift(1).rolling(entry_n, min_periods=entry_n).min().to_numpy()
    hi_x = pd.Series(h).shift(1).rolling(exit_n, min_periods=exit_n).max().to_numpy()
    lo_x = pd.Series(l).shift(1).rolling(exit_n, min_periods=exit_n).min().to_numpy()

    equity = 1.0
    pos = 0.0
    eq_curve, rets = [], []
    trades = 0
    warm = max(entry_n, exit_n, atr_period) + 1
    lo = max(start_idx, warm)
    for t in range(lo, n):
        equity += pos * (c[t] - c[t - 1])               # P&L по позиции с прошлого бара
        rets.append((pos * (c[t] - c[t - 1])) / equity if equity > 0 else 0.0)
        a = atr[t]
        if not np.isfinite(a) or a <= 0 or equity <= 0:
            eq_curve.append(equity)
            continue
        target = risk_frac * equity / a
        new = pos
        if pos == 0:
            if c[t] > hi_e[t]:
                new = target
            elif allow_short and c[t] < lo_e[t]:
                new = -target
        elif pos > 0:
            new = (-target if (allow_short and c[t] < lo_e[t]) else 0.0) if c[t] < lo_x[t] else target
        else:
            new = (target if c[t] > hi_e[t] else 0.0) if c[t] > hi_x[t] else -target
        d = abs(new - pos)
        if d > 1e-12:
            equity -= d * c[t] * (fee + slip)
            if (new == 0) != (pos == 0) or np.sign(new) != np.sign(pos):
                trades += 1
        pos = new
        eq_curve.append(equity)
    return np.array(eq_curve), np.array(rets), trades


def stat(eq, rets, c_seg):
    if len(eq) < 10 or eq[0] <= 0:
        return dict(ret=0.0, sharpe=0.0, maxdd=0.0, bh=0.0)
    total = eq[-1] / eq[0] - 1
    sd = rets.std()
    sharpe = (rets.mean() / sd * np.sqrt(BARS_PER_YEAR)) if sd > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    maxdd = float(((eq - peak) / np.where(peak > 0, peak, 1)).min())
    bh = c_seg[-1] / c_seg[0] - 1
    return dict(ret=total, sharpe=sharpe, maxdd=maxdd, bh=bh)


def run_symbol(path, split_ms, entry_n, exit_n, allow_short):
    ot, h, l, c = load(path)
    ts = int(np.searchsorted(ot, split_ms))
    eq, rets, tr = backtest(h, l, c, entry_n, exit_n, allow_short, start_idx=ts)
    s = stat(eq, rets, c[ts:ts + len(eq)])
    s["trades"] = tr
    return s


def main():
    with open(UNIVERSE_JSON) as f:
        u = json.load(f)
    span = f"{u['train'][0]}_{u['test'][1]}"
    symbols = list(u["universe"])
    doge = os.path.join(DATA, "DOGEUSDT_bybit_5m_2025-01-01_2026-06-04.csv")
    split = to_ms("2026-04-15")      # held-out: тренду нужна история на прогрев каналов

    print("=" * 78)
    print("ТРЕНД на КОРЗИНЕ (Donchian + vol-target, 5m) — held-out OOS c 2026-04-15")
    print("реальные косты (taker 0.055% + slip 0.05%); risk_frac=1% equity на 1 ATR")
    print("=" * 78)

    for entry_n, exit_n in [(2016, 288), (576, 144)]:    # 7д/1д и 2д/0.5д
        for allow_short in (False, True):
            mode = "long/short" if allow_short else "long-only "
            rows = []
            for sym in symbols:
                p = os.path.join(DATA, f"{sym}_bybit_5m_{span}.csv")
                if os.path.exists(p):
                    rows.append(run_symbol(p, split, entry_n, exit_n, allow_short))
            ret = np.array([r["ret"] for r in rows])
            sh = np.array([r["sharpe"] for r in rows])
            bh = np.array([r["bh"] for r in rows])
            tr = np.array([r["trades"] for r in rows])
            print(f"\nentry={entry_n} exit={exit_n}  {mode}  (корзина {len(rows)} монет)")
            print(f"  портфель (равновзвеш.) OOS ret: {ret.mean()*100:+.1f}%   медиана/монета: {np.median(ret)*100:+.1f}%")
            print(f"  монет в плюсе: {(ret>0).mean()*100:.0f}%   средн.Sharpe: {sh.mean():.2f}   "
                  f"vs buy&hold средн: {bh.mean()*100:+.1f}%   сделок/монета: {tr.mean():.0f}")
        # DOGE отдельно (не отобран по волатильности — непредвзятый якорь)
        ot, h, l, c = load(doge)
        ts = int(np.searchsorted(ot, split))
        for allow_short in (False, True):
            eq, rets, t_ = backtest(h, l, c, entry_n, exit_n, allow_short, start_idx=ts)
            s = stat(eq, rets, c[ts:ts + len(eq)])
            print(f"  [DOGE {'L/S ' if allow_short else 'long'} entry={entry_n}] OOS ret {s['ret']*100:+.1f}%  "
                  f"Sharpe {s['sharpe']:.2f}  DD {s['maxdd']*100:.0f}%  bh {s['bh']*100:+.0f}%  trades {t_}")


if __name__ == "__main__":
    main()
