"""Диагностика трендового финалиста 28d/1d: что за 27 сделок, откуда просадка,
зарабатываем ли на падении. Лонги vs шорты, по фолдам, худшие сделки.

Запуск: python -m examples.trend_diag
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

from examples.trend_screen import load, roll_extreme

CSV5 = Path("Data") / "DOGEUSDT_bybit_5m_2025-01-01_2026-06-04.csv"
COST = 0.0027            # пессимистичные косты (round-trip ~0.54%)
ENTRY_N, EXIT_N = 8064, 288
N_FOLDS = 6


def times():
    T = []
    with open(CSV5, newline="") as f:
        r = csv.reader(f); next(r)
        for x in r:
            T.append(int(x[0]))
    return T


def run():
    H, L, C = load()
    T = times()
    n = len(C)
    don_hi = roll_extreme(H, ENTRY_N, True)
    don_lo = roll_extreme(L, ENTRY_N, False)
    ex_hi = roll_extreme(H, EXIT_N, True)
    ex_lo = roll_extreme(L, EXIT_N, False)
    start = ENTRY_N + 1
    pos = 0; entry = 0.0; entry_i = 0
    trades = []
    for i in range(start, n):
        c = C[i]
        if pos > 0 and c < ex_lo[i]:
            trades.append((entry_i, i, +1, c / entry - 1)); pos = 0
        elif pos < 0 and c > ex_hi[i]:
            trades.append((entry_i, i, -1, entry / c - 1)); pos = 0
        if pos == 0:
            if c > don_hi[i]:
                pos = 1; entry = c; entry_i = i
            elif c < don_lo[i]:
                pos = -1; entry = c; entry_i = i
    return trades, T, n


def fold_of(i, n):
    return min(N_FOLDS - 1, i * N_FOLDS // n)


def main():
    trades, T, n = run()

    def d(i):
        return datetime.fromtimestamp(T[i] / 1000, timezone.utc).strftime("%Y-%m-%d")

    print(f"всего сделок: {len(trades)} (косты {COST*200*100:.2f}пп round-trip учтены ниже)\n")
    print(f"{'#':>2} {'сторона':7} {'вход':10} {'выход':10} {'дней':>5} {'ret%':>7} {'net%':>7}")
    longs = shorts = 0
    lpnl = spnl = 0.0
    for k, (ei, xi, side, ret) in enumerate(trades, 1):
        net = (1 + ret) * (1 - COST) ** 2 - 1     # вход+выход
        days = (T[xi] - T[ei]) / 86_400_000
        if side > 0:
            longs += 1; lpnl += net
        else:
            shorts += 1; spnl += net
        print(f"{k:>2} {'LONG' if side>0 else 'SHORT':7} {d(ei):10} {d(xi):10} "
              f"{days:>5.1f} {ret*100:>+6.1f}% {net*100:>+6.1f}%")

    print(f"\nЛОНГИ:  {longs:2d} сделок, суммарно net {lpnl*100:+.0f}пп")
    print(f"ШОРТЫ:  {shorts:2d} сделок, суммарно net {spnl*100:+.0f}пп  "
          f"<-- ЗАРАБАТЫВАЕМ ЛИ НА ПАДЕНИИ?")

    # по фолдам: вклад лонгов/шортов
    print("\nпо фолдам (net пп, по дате ВЫХОДА):")
    fl = [0.0] * N_FOLDS; fs = [0.0] * N_FOLDS
    for (ei, xi, side, ret) in trades:
        net = (1 + ret) * (1 - COST) ** 2 - 1
        f = fold_of(xi, n)
        if side > 0:
            fl[f] += net
        else:
            fs[f] += net
    print("        " + "".join(f"  f{k+1:>5}" for k in range(N_FOLDS)))
    print("лонги   " + "".join(f"{x*100:>+6.0f}" for x in fl))
    print("шорты   " + "".join(f"{x*100:>+6.0f}" for x in fs))

    # худшие сделки
    worst = sorted(trades, key=lambda t: t[3])[:5]
    print("\n5 худших сделок:")
    for (ei, xi, side, ret) in worst:
        days = (T[xi] - T[ei]) / 86_400_000
        print(f"  {'LONG' if side>0 else 'SHORT':5} {d(ei)}->{d(xi)} "
              f"{days:4.1f}д  {ret*100:+.1f}%")


if __name__ == "__main__":
    main()
