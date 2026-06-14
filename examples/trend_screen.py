"""Быстрый 5m-скринер трендовых конфигов (приближённые косты) для поиска робастной
области параметров. Финалистов потом подтверждаем на честном 1m-движке
(examples.trend_research). Канальная система Turtle: вход по пробою N-канала, выход
по противоположному короткому M-каналу (адаптивный трейлинг, без узкого ATR).

Запуск: python -m examples.trend_screen
"""
import csv
from collections import deque
from pathlib import Path

CSV5 = Path("Data") / "DOGEUSDT_bybit_5m_2025-01-01_2026-06-04.csv"
VAL_DAYS = 120


def load():
    H, L, C = [], [], []
    with open(CSV5, newline="") as f:
        r = csv.reader(f); next(r)
        for x in r:
            H.append(float(x[2])); L.append(float(x[3])); C.append(float(x[4]))
    return H, L, C


def roll_extreme(arr, w, is_max):
    """out[i] = extreme(arr[i-w:i]) — окно из w баров ДО i (исключая i). O(n)."""
    out = [None] * len(arr)
    dq = deque()                       # индексы, монотонная
    for i in range(len(arr)):
        if i > 0:
            j = i - 1
            while dq and ((arr[dq[-1]] <= arr[j]) if is_max else (arr[dq[-1]] >= arr[j])):
                dq.pop()
            dq.append(j)
            while dq[0] <= i - 1 - w:
                dq.popleft()
            out[i] = arr[dq[0]]
    return out


def atr5(H, L, C, period=14):
    tr = [0.0] * len(C)
    for i in range(1, len(C)):
        tr[i] = max(H[i] - L[i], abs(H[i] - C[i - 1]), abs(L[i] - C[i - 1]))
    out = [0.0] * len(C); s = 0.0
    for i in range(len(C)):
        s += tr[i]
        if i >= period:
            s -= tr[i - period]
        out[i] = s / period if i >= period else 0.0
    return out


def backtest(H, L, C, cost, entry_n, exit_n, allow_short=True, filter_ma=0,
             atr_k=0.0, atr_arr=None):
    """Непрерывный прогон по всей истории. Возвращает (eq_curve, trades).
    atr_k>0 -> адаптивный катастроф-стоп на atr_k*ATR от входа (по close)."""
    don_hi = roll_extreme(H, entry_n, True)
    don_lo = roll_extreme(L, entry_n, False)
    ex_hi = roll_extreme(H, exit_n, True)
    ex_lo = roll_extreme(L, exit_n, False)
    ma = None
    if filter_ma:
        ma = [None] * len(C); s = 0.0
        for i in range(len(C)):
            s += C[i]
            if i >= filter_ma:
                s -= C[i - filter_ma]
            if i >= filter_ma - 1:
                ma[i] = s / filter_ma

    eq = 1.0
    pos = 0; entry = 0.0; stop = 0.0
    trades = []
    eq_curve = [1.0] * len(C)
    start = max(entry_n, exit_n, filter_ma) + 1
    for i in range(len(C)):
        c = C[i]
        if i >= start:
            # катастроф-стоп (адаптивный, по ATR от входа) — раньше канального
            if atr_k > 0 and pos > 0 and c < stop:
                eq *= (1 + (c / entry - 1)) * (1 - cost); trades.append((1, c / entry - 1)); pos = 0
            elif atr_k > 0 and pos < 0 and c > stop:
                eq *= (1 + (entry / c - 1)) * (1 - cost); trades.append((-1, entry / c - 1)); pos = 0
            elif pos > 0 and c < ex_lo[i]:
                eq *= (1 + (c / entry - 1)) * (1 - cost); trades.append((1, c / entry - 1)); pos = 0
            elif pos < 0 and c > ex_hi[i]:
                eq *= (1 + (entry / c - 1)) * (1 - cost); trades.append((-1, entry / c - 1)); pos = 0
            if pos == 0:
                long_ok = ma is None or ma[i] is None or c > ma[i]
                short_ok = ma is None or ma[i] is None or c < ma[i]
                if c > don_hi[i] and long_ok:
                    pos = 1; entry = c; eq *= (1 - cost)
                    stop = entry - atr_k * atr_arr[i] if atr_k > 0 else 0.0
                elif allow_short and c < don_lo[i] and short_ok:
                    pos = -1; entry = c; eq *= (1 - cost)
                    stop = entry + atr_k * atr_arr[i] if atr_k > 0 else 0.0
        eq_curve[i] = eq
    return eq_curve, trades


N_FOLDS = 6
COST = 0.0027            # пессимистичные косты для sweep


def fold_returns(eq_curve, bounds):
    return [eq_curve[b - 1] / eq_curve[a] - 1 for a, b in zip(bounds[:-1], bounds[1:])]


def maxdd(eq):
    peak = -1e18; dd = 0.0
    for e in eq:
        peak = max(peak, e); dd = min(dd, e / peak - 1)
    return dd


def split_pp(trades, cost):
    """суммарный net по лонгам/шортам (в проц.пунктах, аддитивно)."""
    lp = sum((1 + r) * (1 - cost) ** 2 - 1 for s, r in trades if s > 0)
    sp = sum((1 + r) * (1 - cost) ** 2 - 1 for s, r in trades if s < 0)
    return lp, sp


def main():
    H, L, C = load()
    n = len(C)
    bounds = [int(n * k / N_FOLDS) for k in range(N_FOLDS + 1)]
    A = atr5(H, L, C, 14)
    print(f"5m баров {n:,} | косты {COST*200*100:.2f}пп round-trip | ATR-катастроф-стоп")
    print(f"{'entry/exit/stop':16}{'ВСЕГО':>8}{'DD':>7}{'n':>4}{'long':>7}{'short':>7}  фолды(+)")
    for entry_n, exit_n in ((8064, 288), (8064, 864), (4032, 288)):
        for atr_k in (0.0, 4.0, 6.0, 10.0):
            eqc, trades = backtest(H, L, C, COST, entry_n, exit_n, atr_k=atr_k, atr_arr=A)
            total = eqc[-1] - 1
            fr = fold_returns(eqc, bounds)
            lp, sp = split_pp(trades, COST)
            pf = sum(1 for x in fr if x > 0)
            sk = "off" if atr_k == 0 else f"{atr_k:.0f}atr"
            ed = f"{entry_n//288}d/{exit_n//288}d/{sk}"
            print(f"{ed:16}{total*100:+7.0f}%{maxdd(eqc)*100:+7.0f}%{len(trades):>4}"
                  f"{lp*100:>+6.0f}{sp*100:>+6.0f}  {pf}/{N_FOLDS}")


if __name__ == "__main__":
    main()
